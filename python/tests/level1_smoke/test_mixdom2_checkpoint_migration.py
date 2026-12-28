"""Migration test: legacy shared-S + class_gamma checkpoints load cleanly
as per-class S_exch checkpoints.

Old format: class_S_exch shape (A, A), class_gamma shape (C,).
New format: class_S_exch shape (C, A, A), no class_gamma.

The load path in train_pfam._load_checkpoint absorbs class_gamma[c]
into S_c by scaling: S_c = gamma[c] * S_shared. This preserves Q_c
exactly since Q_c = gamma_c * S_shared * pi_c = (gamma_c * S_shared) * pi_c.
"""

import numpy as np
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tkfmixdom.scripts.train_pfam import _save_checkpoint, _load_checkpoint


def _fake_params_v1(n_dom=2, n_frag=1, n_classes=3, seed=0):
    rng = np.random.RandomState(seed)
    params = {
        'main_ins': 0.1, 'main_del': 0.12,
        'dom_ins': np.full(n_dom, 0.1),
        'dom_del': np.full(n_dom, 0.12),
        'dom_weights': np.ones(n_dom) / n_dom,
        'frag_weights': np.ones((n_dom, n_frag)) / n_frag,
        'ext_rates': np.full((n_dom, n_frag, n_frag), 0.3),
        'n_classes': n_classes,
        'class_pis': rng.dirichlet(np.ones(20), n_classes),
        'classdist': np.ones((n_dom, n_frag, n_classes)) / n_classes,
    }
    return params


def test_legacy_shared_S_checkpoint_loads_as_per_class():
    """Save a pre-D1 checkpoint (shared 2-D S + class_gamma), load it with
    current code, confirm S_exch is upscaled to (C, A, A) with each
    class's gamma absorbed."""
    n_cls = 3
    params = _fake_params_v1(n_classes=n_cls)

    # Simulate the legacy layout by directly writing both fields
    # into the npz the way the old _save_checkpoint did.
    S_shared = np.eye(20) * 0.0 + np.ones((20, 20)) * 0.5
    np.fill_diagonal(S_shared, 0.0)
    S_shared = (S_shared + S_shared.T) / 2.0
    gamma = np.array([0.5, 1.0, 2.0])

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'legacy.npz')

        save = {
            'main_ins': np.float64(params['main_ins']),
            'main_del': np.float64(params['main_del']),
            'dom_ins': params['dom_ins'],
            'dom_del': params['dom_del'],
            'dom_weights': params['dom_weights'],
            'frag_weights': params['frag_weights'],
            'ext_rates': params['ext_rates'],
            'n_classes_frag': np.int32(n_cls),
            'classdist': params['classdist'],
            'class_pis': params['class_pis'],
            'class_S_exch': S_shared,          # 2-D legacy
            'class_gamma': gamma,               # legacy rate multipliers
            'em_iter': np.int32(0),
            'step_file_idx': np.int32(0),
            'log_probs': np.array([]),
            '_config': np.array('{}'),
        }
        np.savez_compressed(path, **save)

        loaded, *_ = _load_checkpoint(path)

    assert 'class_S_exch' in loaded
    assert 'class_gamma' not in loaded, (
        "class_gamma should not survive the migration — "
        "gamma is absorbed into S_c")

    S_loaded = loaded['class_S_exch']
    assert S_loaded.shape == (n_cls, 20, 20), (
        f"expected (3, 20, 20), got {S_loaded.shape}")

    # Each class's S should equal gamma_c * S_shared — this preserves
    # the effective rate matrix Q_c = gamma_c * S_shared * pi_c
    # exactly under the new parameterization Q_c = S_c * pi_c.
    for cc in range(n_cls):
        np.testing.assert_allclose(S_loaded[cc], gamma[cc] * S_shared,
                                   rtol=1e-10,
                                   err_msg=f"class {cc} S_c != gamma_c * S_shared")


def test_modern_per_class_checkpoint_roundtrip():
    """A current-format checkpoint (C, A, A) S_exch round-trips identically."""
    n_cls = 2
    params = _fake_params_v1(n_classes=n_cls)

    rng = np.random.RandomState(7)
    S_per_class = rng.uniform(0.1, 1.0, size=(n_cls, 20, 20))
    for cc in range(n_cls):
        np.fill_diagonal(S_per_class[cc], 0.0)
        S_per_class[cc] = (S_per_class[cc] + S_per_class[cc].T) / 2.0
    params['class_S_exch'] = S_per_class

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'modern.npz')
        _save_checkpoint(path, params, {}, 0, 0, [], {}, None, None, None, None)
        loaded, *_ = _load_checkpoint(path)

    np.testing.assert_allclose(loaded['class_S_exch'], S_per_class,
                               rtol=1e-10)
    assert 'class_gamma' not in loaded
