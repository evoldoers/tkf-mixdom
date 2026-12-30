"""Stripping a checkpoint to an inference-only card.

The card drops ``dom_Qs`` because it is the exact product of the stored
exchangeabilities and equilibria. That is the one lossy-looking step, so
what is pinned here is the guard: if the identity does not hold, the
stripper refuses rather than writing a card that cannot reproduce the fit.
"""

import pathlib

import numpy as np
import pytest

from tkfmixdom.scripts.make_model_card import KEEP, check_derivable, reconstruct_Q, strip

pytestmark = pytest.mark.fast


def _checkpoint(tmp_path, n_dom=2, consistent=True, name="ckpt.npz"):
    """A checkpoint with both the arrays inference needs and training state."""
    rng = np.random.default_rng(0)
    S = rng.random((n_dom, 20, 20))
    S = S + np.transpose(S, (0, 2, 1))          # exchangeabilities are symmetric
    pis = rng.random((n_dom, 20))
    pis /= pis.sum(axis=1, keepdims=True)
    Q = reconstruct_Q(S, pis)
    if not consistent:
        Q = Q + 1.0                             # no longer the product

    arrays = {
        "_config": np.array('{"n_dom": %d, "n_frag": 1}' % n_dom),
        "main_ins": np.array(0.013), "main_del": np.array(0.014),
        "dom_ins": rng.random(n_dom), "dom_del": rng.random(n_dom),
        "dom_weights": np.full(n_dom, 1.0 / n_dom),
        "dom_S_exch": S, "dom_pis": pis, "dom_Qs": Q,
        "class_S_exch": S.copy(), "class_pis": pis.copy(),
        "classdist": rng.random((n_dom, 1, n_dom)),
        "ext_rates": rng.random((n_dom, 1, 1)),
        "frag_weights": np.ones((n_dom, 1)),
        "n_classes_frag": np.array(n_dom, dtype=np.int32),
        # Training state, all of which the card should drop.
        "log_probs": rng.random(1610),
        "svi_rng_state_keys": rng.integers(0, 2 ** 31, 624).astype(np.uint32),
        "ss_match_counts": rng.random((20, 20)),
        "em_iter": np.array(1620, dtype=np.int32),
        "best_val_ll": np.array(-2.3e7),
    }
    path = tmp_path / name
    np.savez(path, **arrays)
    return path, arrays


def test_card_keeps_what_inference_reads_and_nothing_else(tmp_path):
    path, _ = _checkpoint(tmp_path)
    out = tmp_path / "card.npz"
    strip(path, out, quiet=True)
    assert set(np.load(out, allow_pickle=True).files) == set(KEEP)


def test_card_values_are_unchanged(tmp_path):
    path, arrays = _checkpoint(tmp_path)
    out = tmp_path / "card.npz"
    strip(path, out, quiet=True)
    card = np.load(out, allow_pickle=True)
    for key in KEEP:
        if key == "_config":
            assert str(card[key]) == str(arrays[key])
        else:
            assert np.array_equal(card[key], arrays[key]), f"{key} changed"


def test_dropping_the_generators_is_lossless(tmp_path):
    path, arrays = _checkpoint(tmp_path)
    out = tmp_path / "card.npz"
    strip(path, out, quiet=True)
    card = np.load(out, allow_pickle=True)
    again = reconstruct_Q(card["dom_S_exch"], card["dom_pis"])
    assert np.abs(again - arrays["dom_Qs"]).max() == 0.0


def test_stripper_refuses_when_the_identity_fails(tmp_path):
    """The guard that makes dropping dom_Qs safe rather than hopeful."""
    path, _ = _checkpoint(tmp_path, consistent=False)
    with pytest.raises(SystemExit) as e:
        strip(path, tmp_path / "card.npz", quiet=True)
    message = str(e.value)
    assert "dom_Qs" in message and "Refusing" in message
    assert not (tmp_path / "card.npz").exists()


def test_check_derivable_reports_the_error(tmp_path):
    good, _ = _checkpoint(tmp_path, name="good.npz")
    bad, _ = _checkpoint(tmp_path, consistent=False, name="bad.npz")
    assert check_derivable(np.load(good, allow_pickle=True)) == 0.0
    assert check_derivable(np.load(bad, allow_pickle=True)) > 0.5


def test_a_file_that_is_not_a_checkpoint_is_refused(tmp_path):
    path = tmp_path / "other.npz"
    np.savez(path, unrelated=np.zeros(3))
    with pytest.raises(SystemExit) as e:
        strip(path, tmp_path / "card.npz", quiet=True)
    assert "missing" in str(e.value)


def test_card_is_smaller_than_the_checkpoint(tmp_path):
    import os
    path, _ = _checkpoint(tmp_path)
    out = tmp_path / "card.npz"
    strip(path, out, quiet=True)
    assert os.path.getsize(out) < os.path.getsize(path)


def test_cards_in_the_wheel_match_a_fresh_strip(tmp_path):
    """The committed cards must be what the stripper produces today.

    If the stripper's KEEP list changes without the cards being rebuilt,
    the wheel ships something the code no longer describes.
    """
    from tkfmixdom.cli.models import builtin_names, load_model
    for name in builtin_names():
        card = load_model(name)
        import os
        stored = np.load(card.source, allow_pickle=True)
        assert set(stored.files) == set(KEEP), (
            f"{name}.npz holds {sorted(set(stored.files) ^ set(KEEP))} "
            f"against the stripper's KEEP list; rebuild it with "
            f"python -m tkfmixdom.scripts.make_model_card")


def test_every_shipped_parameter_set_has_lambda_below_mu():
    """A card with lambda > mu would now fail at load, not silently mislead.

    Since 2026-12-30 the four joint Pair HMM builders refuse lambda > mu, the
    `(1 - kappa)` factor into End going negative past kappa = 1. The committed
    cards and reference fits are what `tkf align --model d3f1` loads, so a
    future card built from a checkpoint where some domain type inverted would
    turn into a ValueError at inference time rather than at the point the card
    was made. The M-steps guarantee mu > lambda, so this should never fire; it
    fires on the one thing that could get past them, which is a card built by
    some other route.

    Checked here rather than in `make_model_card.py` because the question is
    about what is committed, not about what the stripper does to it.
    """
    root = pathlib.Path(__file__).resolve().parents[2]
    sets = sorted((root / 'tkfmixdom' / 'models').glob('*.npz'))
    sets += sorted((root / 'params' / 'best').glob('*.npz'))
    assert len(sets) >= 6, f'only found {len(sets)} parameter sets'

    # ('lam', 'mu') is the cherry-EM fits' spelling; the cards use the
    # 'main_'/'dom_' prefixes, and dom_* carries one entry per domain type.
    pairs = [('lam', 'mu'), ('main_ins', 'main_del'), ('dom_ins', 'dom_del')]
    checked = 0
    for path in sets:
        stored = np.load(path, allow_pickle=True)
        for ins_key, del_key in pairs:
            if ins_key not in stored.files or del_key not in stored.files:
                continue
            ins = np.atleast_1d(stored[ins_key]).ravel()
            dele = np.atleast_1d(stored[del_key]).ravel()
            assert ins.shape == dele.shape, (
                f'{path.name}: {ins_key} and {del_key} disagree in shape')
            for i, (a, b) in enumerate(zip(ins, dele)):
                checked += 1
                assert a < b, (
                    f'{path.name}: {ins_key}[{i}] = {a} is not below '
                    f'{del_key}[{i}] = {b}, so building a joint Pair HMM from '
                    f'this parameter set now raises')
    assert checked >= 14, (
        f'only {checked} rate pairs were examined; the key spellings above '
        f'have probably drifted from what the files use')
