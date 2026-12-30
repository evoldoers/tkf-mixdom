"""One rule for letters in every training reader: lower case is a residue, and
a sequence holding a wildcard is refused.

Each reader used to carry its own copy of this, and the copies disagreed: the
pairs MixDom trained on had lost every lower-case residue. So the first tests
here put the same alignment through every reader.
"""
import argparse
import json
import subprocess
import sys

import numpy as np
import pytest

from tkfmixdom.jax.util import training_alignment as ta
from tkfmixdom.jax.util.pair_format import AMINO_ACIDS, decode_pair
from tkfmixdom.scripts import (
    build_mixfrag_cherry_counts, build_tkf92_cherry_counts, maraschino,
    precompile_pairs, train_pfam,
)

NAMES = ["a", "b", "c", "d", "e"]
ROWS = ["ACD.EFGHIKLMNPQRSTVWY",
        "ACDWEFG.IKLMNPQRSTVWY",
        "CCD.EYGHIRL..PQKSTVWF",
        "CCDWEYGHIRLM.PQKSTVW.",
        "GCD.EYAHIRLMNPQKTTVWF"]
# w is e's sibling, so where w is refused, or absent, their cherry is not used
TREE = "(((a:0.1,b:0.1):0.1,(c:0.12,d:0.1):0.1):0.1,(e:0.2,w:0.1):0.3);\n"
LOWER = [r[:3] + r[3:8].lower() + r[8:] for r in ROWS]


def _write(tmp_path, names, rows):
    (tmp_path / "trees").mkdir(exist_ok=True)
    (tmp_path / "trees" / "PF1.nwk").write_text(TREE)
    path = tmp_path / "PF1.sto"
    path.write_text("# STOCKHOLM 1.0\n"
                    + "".join(f"{n} {r}\n" for n, r in zip(names, rows)) + "//\n")
    return str(path)


def _shards(path, tmp_path):
    records, _ = precompile_pairs._process_family(path)
    return records


def _trainer(path, tmp_path):
    return [[np.asarray(v).tolist() for v in pair]
            for pair in train_pfam.StockholmPairSource([path]).load_all_pairs()]


def _trainer_e_step(path, tmp_path, index=False):
    """The statistics one E-step takes from the file, with every pair in it."""
    from tkfmixdom.jax.core.protein import rate_matrix_lg
    from tkfmixdom.jax.models.compiled import init_mixdom_params
    from tkfmixdom.jax.models.mixdom import n_states, state_types
    from tkfmixdom.jax.simulate.msa import alignment_to_states
    from tkfmixdom.jax.util.sto_index import StoIndex
    keys = ("main_ins", "main_del", "dom_ins", "dom_del", "dom_weights",
            "frag_weights", "ext_rates")
    params = dict(zip(keys, init_mixdom_params(0.05, 0.06, 1, 1, seed=0)))
    sto = StoIndex(path) if index else None
    got = train_pfam._process_file_pairs(
        path, train_pfam._build_pairs_for_file(0, path, sto_index=sto), params,
        state_types(1, 1), *rate_matrix_lg(), n_states(1, 1), alignment_to_states,
        sto_index=sto)
    return {k: v for k, v in got.items() if k in ("total_ll", "n_pairs", "match_counts", "agg_n_chi")}


def _trainer_e_step_indexed(path, tmp_path):
    return _trainer_e_step(path, tmp_path, index=True)


def _trainer_manifest(path, tmp_path):
    names, _ = ta.parse_stockholm(path)
    manifest, t = train_pfam.build_pair_manifest([path])
    return t, [(names[m["row1"]], names[m["row2"]], float(m["t_est"]), int(m["n_cols"]))
               for m in manifest]


def _maraschino(path, tmp_path):
    edges, _ = maraschino.geom_bin_edges(8)
    C, B, n = maraschino._count_one_msa(path, 8, edges)
    return dict(C, B=B, n=n)


def _tree_counts(module):
    def read(path, tmp_path):
        got = module.process_family(("PF1", str(tmp_path), str(tmp_path / "trees"),
                                     str(tmp_path), 8, None, False))
        assert got["status"] == "ok"
        return dict(np.load(tmp_path / "PF1.npz"))
    return read


READERS = {
    "shards": _shards, "trainer": _trainer, "trainer, E-step": _trainer_e_step,
    "trainer, E-step, indexed file": _trainer_e_step_indexed,
    "trainer, manifest": _trainer_manifest, "maraschino": _maraschino,
    "TKF92 counts": _tree_counts(build_tkf92_cherry_counts),
    "MixFrag counts": _tree_counts(build_mixfrag_cherry_counts),
}


def _same(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            np.testing.assert_array_equal(x[k], y[k], err_msg=k)
    else:
        assert x == y


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_lower_case_is_read_as_upper(reader, tmp_path):
    want = reader(_write(tmp_path, NAMES, ROWS), tmp_path)
    assert len(want)
    _same(reader(_write(tmp_path, NAMES, LOWER), tmp_path), want)


@pytest.mark.parametrize("letter", "XxBZJUO*?")
@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_a_row_with_a_wildcard_leaves_no_trace(reader, letter, tmp_path):
    want = reader(_write(tmp_path, NAMES, ROWS), tmp_path)
    # e's nearest relative by far, so that it would be paired if it were read
    row = ROWS[4][:6] + letter + ROWS[4][7:]
    for at in (0, 2, 5):
        names, rows = NAMES[:at] + ["w"] + NAMES[at:], ROWS[:at] + [row] + ROWS[at:]
        _same(reader(_write(tmp_path, names, rows), tmp_path), want)


def test_the_shards_hold_the_residues_of_the_file(tmp_path):
    records, n_refused = precompile_pairs._process_family(
        _write(tmp_path, NAMES + ["w"], LOWER + ["X" * len(ROWS[0])]))
    assert n_refused == 1
    ungapped = {r.replace(".", "") for r in ROWS}
    for rec in records:
        assert {rec["x"], rec["y"]} <= ungapped
    # a and b: one insertion, one deletion, every other column a match
    paths = [r["a"] for r in records
             if {r["x"], r["y"]} == {ROWS[0].replace(".", ""), ROWS[1].replace(".", "")}]
    assert paths == ["M3I1M3D1M13", "M3D1M3I1M13"]


def test_every_character_is_a_residue_a_gap_or_refused():
    for code in range(256):
        c = chr(code)
        if c.upper() in AMINO_ACIDS and c.isascii():
            assert ta.row_codes(c)[0] == AMINO_ACIDS.index(c.upper())
        elif c in "-.":
            assert ta.row_codes(c)[0] == ta.GAP
        else:
            assert ta.has_wildcard(c)
            with pytest.raises(ValueError, match="neither an amino acid nor a gap"):
                ta.row_codes("AC" + c)
    assert ta.has_wildcard("AC\u0394")          # and what latin-1 has no room for


@pytest.mark.parametrize("count", [
    lambda a, b: build_mixfrag_cherry_counts.counts_from_cherries([(a, b, 0.1)]),
    lambda a, b: maraschino.count_adjacencies_pair(a, b),
    lambda a, b: maraschino.count_singlet_bigrams(b),
    ta.aligned_pair,
])
def test_counting_a_wildcard_directly_is_an_error(count):
    count("ACDEF", "ac-EF")
    with pytest.raises(ValueError, match="'X' at column 2"):
        count("ACDEF", "ACXEF")


# ---- the choice of pairs, against a plain statement of it

def _plain_distance(r1, r2):
    both = [(a, b) for a, b in zip(r1.upper(), r2.upper())
            if a in AMINO_ACIDS and b in AMINO_ACIDS]
    return sum(a != b for a, b in both) / len(both) if both else 1.0


def _plain_composition(row):
    row = [c for c in row.upper() if c in AMINO_ACIDS]
    return np.array([row.count(a) for a in AMINO_ACIDS]) / max(len(row), 1)


def _plain_cherries(rows):
    n = len(rows)
    if n <= 50:
        d = {(i, j): _plain_distance(rows[i], rows[j])
             for i in range(n) for j in range(i + 1, n)}
    else:
        c = [_plain_composition(r) for r in rows]
        d = {(i, j): float(((c[i] - c[j]) ** 2).sum())
             for i in range(n) for j in range(i + 1, n)}
    left, pairs = set(range(n)), []
    while len(left) > 1:
        i, j = min((p for p in d if p[0] in left and p[1] in left), key=lambda p: (d[p], p))
        left -= {i, j}
        pairs.append((i, j))
    return pairs


def _family(rng, n, length=12):
    # few letters and short rows, so that many distances tie
    return ["".join(rng.choice(list("ACacD.-"), length)) for _ in range(n)]


@pytest.mark.parametrize("n", [0, 1, 2, 3, 8, 49, 50, 51, 70])
def test_pairs_are_the_nearest_first(n):
    rng = np.random.RandomState(n)
    for _ in range(3):
        rows = _family(rng, n)
        want = [(i, j) for i, j in _plain_cherries(rows)
                if set(rows[i] + rows[j]) - {".", "-"}]
        pairs, n_refused = ta.cherry_pairs(rows)
        assert [(i, j) for i, j, _ in pairs] == want and n_refused == 0
        for i, j, t in pairs:
            assert t == pytest.approx(ta.pdist_to_evo_time(_plain_distance(rows[i], rows[j])))


def test_indices_are_into_the_file_and_the_cap_counts_usable_rows():
    rng = np.random.RandomState(0)
    clean = _family(rng, 30)
    at = [0, 0, 7, 20, 30]
    rows, where = list(clean), list(range(30))
    for k in reversed(at):
        rows.insert(k, "X" + "A" * 11)
        where = [w + (w >= k) for w in where]
    want, _ = ta.cherry_pairs(clean)
    got, n_refused = ta.cherry_pairs(rows)
    assert n_refused == len(at)
    assert got == [(where[i], where[j], t) for i, j, t in want]
    # 30 usable rows: a cap of 30 draws nothing, a smaller one draws the same rows
    assert ta.cherry_pairs(rows, max_seqs=30, seed=1)[0] == got
    want, _ = ta.cherry_pairs(clean, max_seqs=10, seed=3)
    capped, _ = ta.cherry_pairs(rows, max_seqs=10, seed=3)
    assert len(want) == 5
    assert capped == [(where[i], where[j], t) for i, j, t in want]


def test_time_for_a_fraction_of_mismatches():
    # Poisson correction with 19/20 as saturation, by hand
    assert ta.pdist_to_evo_time(0.0) == 0
    assert ta.pdist_to_evo_time(0.19) == pytest.approx(0.2231435513)     # -ln 0.8
    assert ta.pdist_to_evo_time(0.475) == pytest.approx(0.6931471806)    # -ln 0.5
    assert ta.pdist_to_evo_time(0.9025) == pytest.approx(2.9957322736)   # -ln 0.05
    assert ta.pdist_to_evo_time(0.945) == ta.pdist_to_evo_time(1.0) == 5.0


def test_rows_with_little_in_common():
    assert ta.cherry_pairs(["AC--", "--DE"]) == ([(0, 1, 5.0)], 0)   # no shared column
    assert ta.cherry_pairs(["----", "-..-"]) == ([], 0)              # nothing at all
    a, b = ta.aligned_pair("A-C.d", "A-.gD")
    assert a.tolist() == [0, 1, -1, 2] and b.tolist() == [0, -1, 5, 2]


def test_the_seed_changes_which_rows_are_drawn():
    rows = _family(np.random.RandomState(0), 40)
    assert ta.cherry_pairs(rows, 10, seed=1) == ta.cherry_pairs(rows, 10, seed=1)
    assert ta.cherry_pairs(rows, 10, seed=1) != ta.cherry_pairs(rows, 10, seed=2)


@pytest.mark.parametrize("suffix", [".sto", ".sto.gz"])
def test_the_indexed_file_holds_the_same_rows(suffix, tmp_path):
    import gzip
    from tkfmixdom.jax.util.sto_index import StoIndex
    text = "# STOCKHOLM 1.0\r\n" + "".join(
        f"{n}  {r}{end}\n" for n, r, end in zip(NAMES, LOWER, ["", " ", "\t", "\r", " \r"])) + "//\n"
    path = tmp_path / ("PF1" + suffix)
    path.write_bytes(gzip.compress(text.encode()) if suffix.endswith("gz") else text.encode())
    index = StoIndex(str(path))
    rows = [index.get_sequence(i) for i in range(len(index))]
    assert (index.names, rows) == ta.parse_stockholm(path) == (NAMES, LOWER)


def test_interleaved_blocks_are_joined(tmp_path):
    path = tmp_path / "x.sto"
    path.write_text("# STOCKHOLM 1.0\na AC\nb AD\n\na de\nb .E\n//\n")
    assert ta.parse_stockholm(path) == (["a", "b"], ["ACde", "AD.E"])


@pytest.mark.parametrize("suffix", [".sto", ".sto.gz"])
def test_the_index_joins_interleaved_blocks_too(suffix, tmp_path):
    """A file written in blocks gives each sequence whole, not its first block.

    The index used to take a block as a sequence, so a pair drawn from such a
    file was a pair of fragments, with the rest of both sequences lost.
    """
    import gzip
    from tkfmixdom.jax.util.sto_index import StoIndex
    half = len(LOWER[0]) // 2
    text = ("# STOCKHOLM 1.0\n"
            + "".join(f"{n}  {r[:half]}\n" for n, r in zip(NAMES, LOWER)) + "\n"
            + "#=GC RF  " + "x" * (len(LOWER[0]) - half) + "\n"
            + "".join(f"{n}  {r[half:]}\n" for n, r in zip(NAMES, LOWER)) + "//\n")
    path = tmp_path / ("PF1" + suffix)
    path.write_bytes(gzip.compress(text.encode()) if suffix.endswith("gz") else text.encode())
    index = StoIndex(str(path))
    assert len(index) == len(NAMES)
    rows = [index.get_sequence(i) for i in range(len(index))]
    assert (index.names, rows) == ta.parse_stockholm(path) == (NAMES, LOWER)
    assert index.get_pair(0, 1) == (LOWER[0], LOWER[1])


def test_rows_of_different_lengths_are_an_error():
    with pytest.raises(ValueError, match="differ in length"):
        ta.cherry_pairs(["ACD", "AC"])
    with pytest.raises(ValueError, match="differ in length"):
        ta.aligned_pair("ACD", "AC")


# ---- what was read under the old rule is not mixed with what is read under this one

def _forget_rule(path):
    """Make a checkpoint look as if it were older than the rule."""
    saved = dict(np.load(path, allow_pickle=True))
    key = next(k for k in ("config", "_config", "_metadata") if k in saved)
    config = json.loads(str(saved[key]))
    assert config.pop("residue_rule") == ta.RESIDUE_RULE
    config.pop("val_residue_rule", None)
    np.savez(path, **dict(saved, **{key: np.array(json.dumps(config))}))


def _run(script, *argv):
    return subprocess.run([sys.executable, "-m", f"tkfmixdom.scripts.{script}",
                           *map(str, argv)], capture_output=True, text=True)


@pytest.mark.parametrize("mode,way_out", [
    (["--budget-hours", "0.05"], "--rebuild-manifest"), ([], "--rebuild-manifest"),
    (["--svi-bw", "--svi-batch", "4"], "--fresh")], ids=["budget", "EM", "svi-BW"])
def test_a_run_goes_on_only_from_pairs_read_the_same_way(mode, way_out, tmp_path):
    msa = tmp_path / "msa"
    msa.mkdir()
    _write(msa, NAMES + ["w"], LOWER + ["X" * len(ROWS[0])])
    ckpt = tmp_path / "c.npz"

    def train(n, *more):
        return _run("train_pfam", "--msa-dir", msa, "--n-dom", 1, "--n-frag", 1,
                    "--checkpoint", ckpt, "--cpu-only", "--n-iter", n, *mode, *more)

    first = train(1)
    assert first.returncode == 0, first.stderr[-2000:]
    assert "Refused 1 sequences" in first.stderr
    assert train(2).returncode == 0
    _forget_rule(ckpt)
    before = ckpt.read_bytes()
    stopped = train(3)
    assert stopped.returncode == 1 and way_out in stopped.stderr
    assert ckpt.read_bytes() == before
    went_on = train(3, way_out)
    assert went_on.returncode == 0, went_on.stderr[-2000:]
    assert train(4).returncode == 0


def test_the_rule_of_the_shards_goes_into_the_checkpoint(tmp_path, capsys):
    pytest.importorskip("zstandard")
    _write(tmp_path, NAMES, ROWS)
    out = tmp_path / "shards"
    assert _run("precompile_pairs", "--msa-dir", tmp_path, "--families", "PF1",
                "--out", out).returncode == 0
    source = train_pfam.PrecompiledPairSource(str(out))
    assert train_pfam._corpus_rule(source) == ta.RESIDUE_RULE == train_pfam._corpus_rule(None)
    manifest = json.loads((out / "manifest.json").read_text())
    for old in ({"split": "train"}, "Pfam-A.full.gz", None):
        (out / "manifest.json").write_text(json.dumps({**manifest, "source": old}))
        source = train_pfam.PrecompiledPairSource(str(out))
        assert train_pfam._corpus_rule(source) is None
        train_pfam._require_same_rule({}, {"residue_rule": None}, "")
        with pytest.raises(SystemExit):
            train_pfam._require_same_rule({"residue_rule": ta.RESIDUE_RULE},
                                          {"residue_rule": None}, "")


def test_an_unfinished_shard_directory_names_the_rule(tmp_path):
    precompile_pairs._write_partial_manifest(str(tmp_path), [], 0, 0, 0)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["source"]["residue_rule"] == ta.RESIDUE_RULE


@pytest.mark.parametrize("module", [build_tkf92_cherry_counts, build_mixfrag_cherry_counts])
def test_count_builders_keep_only_counts_made_under_this_rule(module, tmp_path, capsys, monkeypatch):
    def build(*more):
        monkeypatch.setattr(sys, "argv", [
            "x", "--msa-dir", str(tmp_path), "--tree-dir", str(tmp_path / "trees"),
            "--out-dir", str(tmp_path), "--families", "PF1", *more])
        module.main()
        return capsys.readouterr().out

    _write(tmp_path, NAMES, ROWS)
    out = tmp_path / "PF1.npz"
    assert "refused for a wildcard: 0" in build()
    saved = dict(np.load(out))
    assert str(saved["residue_rule"]) == ta.RESIDUE_RULE
    assert "skipped_existing" in build()
    del saved["residue_rule"]
    np.savez(out, **saved)
    before = out.read_bytes()
    with pytest.raises(SystemExit, match="another rule"):
        build()
    assert out.read_bytes() == before
    if module is build_mixfrag_cherry_counts:
        assert "'ok': 1" in build("--no-resume")
        np.savez(tmp_path / "old.npz", **saved)
        with pytest.raises(ValueError, match="another rule"):
            module.aggregate_counts([out, tmp_path / "old.npz"])
    # every cherry refused: reported, and the earlier counts do not stay behind
    _write(tmp_path, NAMES, [ROWS[0], ROWS[1][:-1] + "X", ROWS[2][:-1] + "B", *ROWS[3:]])
    report = build("--no-resume")
    assert "refused for a wildcard: 2" in report and "no_usable_cherries" in report
    assert not out.exists()


@pytest.mark.parametrize("module", [build_tkf92_cherry_counts, build_mixfrag_cherry_counts])
def test_a_refused_cherry_takes_no_place_under_the_cap(module, tmp_path):
    # a and b are the closest; refused, they leave the one place to c and d
    _write(tmp_path, NAMES, [ROWS[0][:-1] + "X", *ROWS[1:]])
    (tmp_path / "trees" / "PF1.nwk").write_text("((a:0.01,b:0.01):0.1,(c:0.2,d:0.2):0.1);")
    got = module.process_family(("PF1", str(tmp_path), str(tmp_path / "trees"),
                                 str(tmp_path), 8, 1, False))
    assert (got["status"], got["n_pairs"], got["n_refused"]) == ("ok", 1, 1)


def test_maraschino_per_file_counts_and_sums_do_not_mix_rules(tmp_path):
    msa = tmp_path / "msa"
    msa.mkdir()
    _write(msa, NAMES, ROWS)
    args = argparse.Namespace(msa_dir=str(msa), out_suffix=".c.npz", n_tau_bins=8,
                              no_resume=False, checkpoint_every=0, log_every=1)
    maraschino.do_count(args)
    maraschino.do_count(args)
    new, old, out = msa / "PF1.c.npz", tmp_path / "old.npz", tmp_path / "sum.npz"

    def add(*inputs):
        maraschino.do_sum(argparse.Namespace(inputs=[str(p) for p in inputs],
                                             out=str(out), log_every=1))
        return maraschino._count_file_rule(out)

    old.write_bytes(new.read_bytes())
    _forget_rule(old)
    assert add(new, new) == ta.RESIDUE_RULE
    assert add(old, old) is None                    # not relabelled
    with pytest.raises(SystemExit):
        add(new, old)
    new.write_bytes(old.read_bytes())
    with pytest.raises(SystemExit):
        maraschino.do_count(args)


def test_mixfrag_s_refuses_letters_that_are_not_residues():
    from tkfmixdom.scripts.train_mixfrag_s import decode_record_compact
    x, y, *_ = decode_record_compact({"x": "ACd", "a": "M3", "y": "acD", "t": 0.1})
    assert x.tolist() == y.tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="not an amino acid"):
        decode_record_compact({"x": "ACX", "a": "M3", "y": "ACD", "t": 0.1})


def test_maraschino_does_not_add_to_counts_made_under_another_rule(tmp_path):
    _write(tmp_path, NAMES, ROWS)
    out = tmp_path / "counts.npz"
    args = argparse.Namespace(msa_dir=str(tmp_path), out=str(out), n_tau_bins=8,
                              no_resume=False, checkpoint_every=0, log_every=1)
    maraschino.do_count(args)
    maraschino.do_count(args)                       # its own file: resumes
    saved = dict(np.load(out))
    meta = json.loads(str(saved["_metadata"]))
    assert meta.pop("residue_rule") == ta.RESIDUE_RULE
    np.savez(out, **dict(saved, _metadata=np.array(json.dumps(meta))))
    before = out.read_bytes()
    with pytest.raises(SystemExit):
        maraschino.do_count(args)
    assert out.read_bytes() == before


def test_a_decoded_shard_record_is_the_aligned_pair(tmp_path):
    path = _write(tmp_path, NAMES, LOWER)
    _, rows = ta.parse_stockholm(path)
    pairs, _ = ta.cherry_pairs(rows)
    records, _ = precompile_pairs._process_family(path)
    assert len(records) == 2 * len(pairs)
    for (i, j, t), rec in zip(pairs, records[::2]):
        a, b = ta.aligned_pair(rows[i], rows[j])
        x, y, *_, t_rec, _, _ = decode_pair(rec)
        assert x.tolist() == a[a >= 0].tolist() and y.tolist() == b[b >= 0].tolist()
        assert t_rec == pytest.approx(t, abs=1e-6)
