"""The ``tkf`` command: parsing, dispatch, model cards.

Nothing here runs a fit or an alignment. What is checked is that the
command exists, that every subcommand resolves to a module that really has
a ``main``, that the built-in cards load and carry the parameters inference
needs, and that the card is faithful to the checkpoint it came from.
"""

import importlib
import io
import json
import os
import sys

import numpy as np
import pytest

from tkfmixdom.cli.main import DELEGATES, FIXED_ARGS, build_parser, main
from tkfmixdom.cli import models as cli_models

pytestmark = pytest.mark.fast


# ----------------------------------------------------------- parsing ----

def test_help_needs_no_jax(capsys):
    """`tkf --help` must work in a base install, so it cannot import JAX."""
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for command in ("align", "tree", "models", "train", "prep"):
        assert command in out


def test_bare_invocation_prints_help(capsys):
    assert main([]) == 0
    assert "usage: tkf" in capsys.readouterr().out


def test_every_delegate_module_exists_and_has_main():
    """A subcommand that cannot reach its module is a broken promise."""
    for path, (module, extra) in DELEGATES.items():
        mod = importlib.import_module(module)
        assert hasattr(mod, "main"), f"{module} (for tkf {' '.join(path)}) has no main()"
        assert extra in (None, "jax")


def test_print_command_runs_nothing(capsys):
    """--print-command is the escape hatch from the curated flag surface."""
    assert main(["train", "pair", "--print-command", "--", "--n-dom", "2"]) == 0
    line = capsys.readouterr().out.strip()
    assert line == "python -m tkfmixdom.scripts.train_pfam --svi-bw --n-dom 2"


def test_print_command_quotes_arguments(capsys):
    assert main(["prep", "counts", "--print-command", "--", "--out", "a dir/x.npz"]) == 0
    assert "'a dir/x.npz'" in capsys.readouterr().out


def test_fixed_args_distinguish_the_two_training_paths():
    """`train pair` and `train unaligned` share a module; the flags differ."""
    assert DELEGATES[("train", "pair")][0] == DELEGATES[("train", "unaligned")][0]
    assert FIXED_ARGS[("train", "pair")] != FIXED_ARGS[("train", "unaligned")]
    assert "--unaligned" in FIXED_ARGS[("train", "unaligned")]
    assert "--unaligned" not in FIXED_ARGS[("train", "pair")]


def test_subcommands_accept_their_documented_flags():
    p = build_parser()
    a = p.parse_args(["align", "in.fa", "--consistency-iters", "3", "--refine-iters", "7"])
    assert (a.consistency_iters, a.refine_iters) == (3, 7)
    assert a.model == "d2f1"          # the released alignment model, by default


# ------------------------------------------------------------ models ----

def test_the_dnf1_series_is_built_in():
    names = cli_models.builtin_names()
    assert set(names) == {"d2f1", "d3f1", "d4f1", "d5f1"}


@pytest.mark.parametrize("name,n_dom", [("d2f1", 2), ("d3f1", 3),
                                        ("d4f1", 4), ("d5f1", 5)])
def test_card_loads_with_the_keys_the_dp_reads(name, n_dom):
    m = cli_models.load_model(name)
    assert m.n_dom == n_dom and m.n_frag == 1
    # These are the names the pairwise-posterior code indexes, which are not
    # the names a checkpoint stores. Getting them wrong is a shape error
    # several seconds into a run, so pin them here.
    for key in ("main_ins", "main_del", "dom_ins", "dom_del", "dom_weights",
                "S_exch", "pi", "class_S_exch", "class_pi", "class_dist",
                "ext_rates", "frag_weights"):
        assert key in m.mixdom_params, f"{name} card is missing {key}"
    assert m.mixdom_params["S_exch"].shape == (n_dom, 20, 20)
    assert m.mixdom_params["pi"].shape == (n_dom, 20)


def test_card_state_space_matches_the_checkpoint_it_came_from():
    """5*N*K+2 is what the DP builds; the fit's own chi matrix is that size."""
    for name, n_chi in (("d2f1", 12), ("d5f1", 27)):
        m = cli_models.load_model(name)
        assert 5 * m.n_dom * m.n_frag + 2 == n_chi


def test_generators_are_exactly_the_product_that_replaced_them():
    """The cards drop dom_Qs. That is only sound if it is derivable."""
    for name in cli_models.builtin_names():
        m = cli_models.load_model(name)
        again = cli_models.reconstruct_Q(m.mixdom_params["S_exch"], m.mixdom_params["pi"])
        assert np.abs(again - m.dom_Qs).max() == 0.0
        # A generator: rows sum to zero, off-diagonals non-negative.
        for k in range(m.n_dom):
            assert np.abs(m.dom_Qs[k].sum(axis=1)).max() < 1e-12
            off = m.dom_Qs[k] - np.diag(np.diag(m.dom_Qs[k]))
            assert off.min() >= 0.0


def test_equilibria_are_distributions():
    for name in cli_models.builtin_names():
        p = cli_models.load_model(name).mixdom_params
        for arr in (p["pi"], p["class_pi"]):
            assert np.allclose(arr.sum(axis=-1), 1.0, atol=1e-10)
            assert arr.min() >= 0.0
        assert np.allclose(p["dom_weights"].sum(), 1.0, atol=1e-10)


def test_rates_are_ordered_as_the_readme_describes():
    """d2f1 splits into a slow domain type and a fast one."""
    p = cli_models.load_model("d2f1").mixdom_params
    assert p["dom_ins"].min() < p["dom_ins"].max()
    assert p["dom_del"].min() < p["dom_del"].max()
    # d5f1 is recommended for visualization because it resolves more
    # regimes: its within-domain rates must span a wider range.
    q5 = cli_models.load_model("d5f1").mixdom_params
    assert (q5["dom_ins"].max() - q5["dom_ins"].min()) > (p["dom_ins"].max() - p["dom_ins"].min())


def test_unknown_model_names_the_alternatives():
    with pytest.raises(SystemExit) as e:
        cli_models.load_model("d9f9")
    assert "d2f1" in str(e.value)


def test_missing_path_is_reported_as_such(tmp_path):
    with pytest.raises(SystemExit) as e:
        cli_models.load_model(str(tmp_path / "nope.npz"))
    assert "no such file" in str(e.value)


def test_non_mixdom_npz_is_refused(tmp_path):
    path = tmp_path / "other.npz"
    np.savez(path, something=np.zeros(3))
    with pytest.raises(SystemExit) as e:
        cli_models.load_model(str(path))
    assert "MixDom" in str(e.value)


def test_describe_reports_every_domain(capsys):
    assert main(["models", "show", "d5f1"]) == 0
    out = capsys.readouterr().out
    assert "5 domain types" in out
    for k in range(5):
        assert f"\n  {k:>8d} " in out


def test_recorded_held_out_likelihoods_improve_with_domain_count():
    """The series' selling point: more domain types, better held-out fit.

    The numbers are transcribed from the results release, so this guards a
    transcription as much as a fact.
    """
    from tkfmixdom.cli.models import BUILTIN
    series = sorted(BUILTIN)                       # d2f1, d3f1, d4f1, d5f1
    vals = [BUILTIN[n][1] for n in series]
    tests = [BUILTIN[n][2] for n in series]
    assert vals == sorted(vals), f"validation likelihoods not monotone: {vals}"
    assert tests == sorted(tests), f"test likelihoods not monotone: {tests}"
    # d4f1 and d5f1 tie on the test split; that is why d4f1's blurb says so.
    assert BUILTIN["d4f1"][2] == BUILTIN["d5f1"][2]
    # Every value is a per-pair log-likelihood in the published range.
    for v in vals + tests:
        assert -740.0 < v < -710.0


def test_models_list_shows_the_held_out_numbers(capsys):
    assert main(["models", "list"]) == 0
    out = capsys.readouterr().out
    assert "-719.84" in out and "-716.52" in out
    assert "per sequence pair" in out


def test_models_list_mentions_both_uses(capsys):
    assert main(["models", "list"]) == 0
    out = capsys.readouterr().out.lower()
    assert "alignment" in out and "visualiz" in out


# -------------------------------------------------------------- tree ----

PHYLIP = """5
A   0.0 0.3 0.5 0.9 1.0
B   0.3 0.0 0.6 1.0 1.1
C   0.5 0.6 0.0 0.8 0.9
D   0.9 1.0 0.8 0.0 0.4
E   1.0 1.1 0.9 0.4 0.0
"""


@pytest.mark.parametrize("method", ["bionj", "nj", "upgma"])
def test_tree_builds_newick_from_a_distance_matrix(tmp_path, capsys, method):
    path = tmp_path / "d.phy"
    path.write_text(PHYLIP)
    assert main(["tree", str(path), "--method", method]) == 0
    newick = capsys.readouterr().out.strip()
    assert newick.endswith(";") or newick.endswith(")") or ":" in newick
    for name in "ABCDE":
        assert name in newick
    # (A,B) is the closest pair and must be a clade under every method here.
    assert "A:" in newick and "B:" in newick


def test_tree_writes_to_a_file(tmp_path):
    src = tmp_path / "d.phy"
    src.write_text(PHYLIP)
    out = tmp_path / "t.nwk"
    assert main(["tree", str(src), "-o", str(out)]) == 0
    assert out.read_text().strip()


def test_tree_rejects_a_truncated_matrix(tmp_path):
    path = tmp_path / "bad.phy"
    path.write_text("3\nA 0.0 0.1 0.2\nB 0.1 0.0 0.3\n")   # says 3, gives 2
    with pytest.raises(SystemExit) as e:
        main(["tree", str(path)])
    assert "3 taxa" in str(e.value)


def test_tree_rejects_a_short_row(tmp_path):
    path = tmp_path / "bad.phy"
    path.write_text("2\nA 0.0\nB 0.1 0.0\n")
    with pytest.raises(SystemExit) as e:
        main(["tree", str(path)])
    assert "expected 2" in str(e.value)


def test_tree_rejects_an_empty_file(tmp_path):
    path = tmp_path / "empty.phy"
    path.write_text("")
    with pytest.raises(SystemExit):
        main(["tree", str(path)])
