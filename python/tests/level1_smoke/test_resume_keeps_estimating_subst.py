"""A fit that estimates per-domain substitution matrices goes on estimating them when it is resumed.

They used to stay exactly as the checkpoint had them, with nothing in the log, while the indel parameters went on
moving: a fit continued by a second command therefore fitted less than the same fit run in one. The paper's own
optimizer-comparison row was affected, its matrices being identical at iteration 200 and at 2,000.
"""
import json
import subprocess
import sys

import numpy as np
import pytest

ROWS = ["ACD.EFGHIKLMNPQRSTVWY", "ACDWEFG.IKLMNPQRSTVWY", "CCD.EYGHIRL..PQKSTVWF",
        "CCDWEYGHIRLM.PQKSTVW.", "GCD.EYAHIRLMNPQKTTVWF", "GCDWEYAHIRLMNPQKTTVWY"]
TREE = "(((a:0.1,b:0.1):0.1,(c:0.12,d:0.1):0.1):0.1,(e:0.2,f:0.1):0.3);\n"


def _script(name, *argv):
    done = subprocess.run([sys.executable, "-m", f"tkfmixdom.scripts.{name}", *map(str, argv)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stderr + done.stdout


@pytest.fixture
def shards(tmp_path):
    """A tiny corpus of precompiled pairs: the form in which the batched E-step runs."""
    pytest.importorskip("zstandard")
    msa = tmp_path / "msa"
    (msa / "trees").mkdir(parents=True)
    (msa / "trees" / "PF1.nwk").write_text(TREE)
    (msa / "PF1.sto").write_text(
        "# STOCKHOLM 1.0\n" + "".join(f"{n} {r}\n" for n, r in zip("abcdef", ROWS)) + "//\n")
    out = tmp_path / "shards"
    _script("precompile_pairs", "--msa-dir", msa, "--families", "PF1", "--out", out)
    return out


def _train(shards, ckpt, iters, *more):
    return _script("train_pfam", "--precompiled-pairs", shards, "--n-dom", 2, "--n-frag", 1, "--n-classes", 1,
                   "--checkpoint", ckpt, "--cpu-only", "--n-iter", iters, "--svi-bw", "--svi-batch", 4, *more)


def _read(path):
    with np.load(path, allow_pickle=True) as data:
        key = "_config" if "_config" in data else "config"
        return ({k: np.array(data[k]) for k in ("dom_Qs", "dom_pis") if k in data},
                int(data["em_iter"]), json.loads(str(data[key])))


def test_a_resumed_fit_keeps_estimating_the_matrices(shards, tmp_path):
    ckpt = tmp_path / "c.npz"
    _train(shards, ckpt, 2, "--estimate-subst", "--fresh")
    before, first_iter, config = _read(ckpt)
    assert first_iter == 2 and config["estimate_subst"] is True
    assert set(before) == {"dom_Qs", "dom_pis"}

    log = _train(shards, ckpt, 4)                      # the flag is NOT given again
    after, second_iter, _ = _read(ckpt)
    assert second_iter == 4
    assert "going on with that" in log
    for key, was in before.items():
        assert not np.allclose(after[key], was), f"{key} did not move after the resume"


def test_a_fit_that_was_not_estimating_them_does_not_start(shards, tmp_path):
    ckpt = tmp_path / "c.npz"
    _train(shards, ckpt, 2, "--fresh")
    before, _, config = _read(ckpt)
    assert config["estimate_subst"] is False
    log = _train(shards, ckpt, 4)
    after, second_iter, _ = _read(ckpt)
    assert second_iter == 4 and "going on with that" not in log
    for key, was in before.items():
        np.testing.assert_array_equal(after[key], was)


def test_an_older_checkpoint_says_so_rather_than_guessing(shards, tmp_path):
    """A checkpoint from before the setting was recorded: the command line decides, and the log says as much."""
    ckpt = tmp_path / "c.npz"
    _train(shards, ckpt, 2, "--estimate-subst", "--fresh")
    saved = dict(np.load(ckpt, allow_pickle=True))
    key = "_config" if "_config" in saved else "config"
    config = json.loads(str(saved[key]))
    assert config.pop("estimate_subst") is True
    np.savez(ckpt, **dict(saved, **{key: np.array(json.dumps(config))}))
    log = _train(shards, ckpt, 4)
    assert "does not say whether" in log and "going on with that" not in log
