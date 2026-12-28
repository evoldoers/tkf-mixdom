"""Regression test: train_pfam._load_maraschino_as_train_params must
forward the MixDom2 per-fragment site-class parameters (classdist,
class_pis, class_S_exch, n_classes) from a Maraschino fit checkpoint.

Without these keys in the returned params dict, the downstream SVI-BW
checkpoint-save guard
    if params.get('n_classes', 0) > 1 and 'classdist' in params:
silently drops the class block, and training proceeds as a
MixDom1 (no site classes) — wasting compute and producing wrong
results. Caught 2026-04-28 in d3f2c3_diag, where 95 SVI-BW iters had
been logged with cd=nan H(cd)=nan diagnostics.
"""

import os
import tempfile

import numpy as np
import pytest


@pytest.fixture
def fake_mixdom2_maraschino_npz(tmp_path):
    """Build a tiny self-consistent Maraschino-format MixDom2 .npz.

    Mirrors the layout that `maraschino.py fit --n-classes>1` writes:
    main_ins/main_del/dom_ins/dom_del/dom_weights/frag_weights/ext_rates
    plus class_pis/class_S_exch/classdist/n_classes_frag, and a _config
    JSON.
    """
    n_dom, n_frag, n_classes, A = 2, 2, 3, 20
    rng = np.random.RandomState(7)
    pis = np.stack([rng.dirichlet(np.ones(A) * 2.0) for _ in range(n_classes)])
    S_pre = rng.gamma(2.0, 1.0, (n_classes, A, A))
    S_pre = (S_pre + np.transpose(S_pre, (0, 2, 1))) / 2
    for c in range(n_classes):
        np.fill_diagonal(S_pre[c], 0.0)
    classdist = np.stack(
        [[rng.dirichlet(np.ones(n_classes) * 2.0) for _ in range(n_frag)]
         for _ in range(n_dom)])
    out = {
        'main_ins': np.float64(0.05),
        'main_del': np.float64(0.10),
        'dom_ins': np.array([0.06, 0.07], dtype=np.float64),
        'dom_del': np.array([0.11, 0.12], dtype=np.float64),
        'dom_weights': np.array([0.6, 0.4], dtype=np.float64),
        'frag_weights': np.array([[0.55, 0.45], [0.5, 0.5]], dtype=np.float64),
        'ext_rates': np.array(
            [[[0.4, 0.0], [0.0, 0.3]],
             [[0.35, 0.0], [0.0, 0.25]]], dtype=np.float64),
        'class_pis': pis,
        'class_S_exch': S_pre,
        'classdist': classdist,
        'n_classes_frag': np.int32(n_classes),
        'em_iter': np.int32(2000),
        't': np.float64(1.0),
        '_config': np.array(
            '{"trainer": "test", "n_dom": 2, "n_frag": 2, "n_classes": 3}'),
    }
    path = tmp_path / "test_mixdom2_maraschino.npz"
    np.savez_compressed(path, **out)
    return str(path), n_dom, n_frag, n_classes, A, pis, S_pre, classdist


def test_load_maraschino_forwards_mixdom2_class_params(fake_mixdom2_maraschino_npz):
    """Regression: _load_maraschino_as_train_params must return n_classes,
    classdist, class_pis, class_S_exch when the Maraschino file has them.
    Without this, downstream training writes a checkpoint with no
    classdist field and silently runs as MixDom1.
    """
    from tkfmixdom.scripts.train_pfam import _load_maraschino_as_train_params

    (path, n_dom, n_frag, n_classes, A,
     pis_in, S_in, cd_in) = fake_mixdom2_maraschino_npz

    result = _load_maraschino_as_train_params(path, n_dom, n_frag)

    assert 'n_classes' in result, \
        "n_classes not forwarded from Maraschino file"
    assert int(result['n_classes']) == n_classes
    for k in ('classdist', 'class_pis', 'class_S_exch'):
        assert k in result, f"{k} missing from train_pfam params"

    assert result['classdist'].shape == (n_dom, n_frag, n_classes)
    assert result['class_pis'].shape == (n_classes, A)
    assert result['class_S_exch'].shape == (n_classes, A, A)

    # Values should round-trip up to maraschino.load_params normalisation
    # (which renormalises pis and classdist row-sums).
    assert np.allclose(result['class_pis'].sum(axis=-1), 1.0, atol=1e-9)
    assert np.allclose(result['classdist'].sum(axis=-1), 1.0, atol=1e-9)


def test_save_checkpoint_persists_classdist_for_mixdom2_warm_init(
        fake_mixdom2_maraschino_npz, tmp_path):
    """Loading from Maraschino → params should produce a saved
    checkpoint that retains classdist/class_pis/class_S_exch/n_classes_frag.
    Reproduces the d3f2c3_diag bug where the checkpoint dropped the
    class block on save.
    """
    from tkfmixdom.scripts.train_pfam import (_load_maraschino_as_train_params,
                              _save_checkpoint, _load_checkpoint)

    path, n_dom, n_frag, n_classes, A, _, _, _ = fake_mixdom2_maraschino_npz
    params = _load_maraschino_as_train_params(path, n_dom, n_frag)

    ckpt = str(tmp_path / "test_save.npz")
    _save_checkpoint(ckpt, params, suff_stats={}, step_file_idx=0,
                       em_iter=0, log_probs=[], config={})

    loaded = np.load(ckpt, allow_pickle=True)
    for k in ('classdist', 'class_pis', 'class_S_exch', 'n_classes_frag'):
        assert k in loaded.files, \
            f"{k} dropped from checkpoint (regression of d3f2c3_diag bug)"

    # Round-trip via _load_checkpoint
    out = _load_checkpoint(ckpt)
    params_back = out[0]
    assert params_back.get('n_classes') == n_classes
    assert params_back['classdist'].shape == (n_dom, n_frag, n_classes)
