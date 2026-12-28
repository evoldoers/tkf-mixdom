"""Tests for the runtime warning attached to
`build_rate_matrix_unit_normalized`.

The audit in commits a1c41ff1b..bfcaae194 noted that a docstring-only
warning is insufficient deterrent against trained-Q misuse. The
function now emits a `UserWarning` on every call unless the caller
explicitly opts out via `acknowledged_lossy=True`.

These tests pin both the warn-by-default behaviour and the
acknowledged-silence opt-out.
"""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from tkfmixdom.jax.core.ctmc import build_rate_matrix_unit_normalized


def _identity_S_pi(A=4):
    S = (np.ones((A, A)) - np.eye(A)).astype(float)
    pi = (np.ones(A) / A).astype(float)
    return jnp.asarray(S), jnp.asarray(pi)


def test_warns_by_default():
    """Calling without acknowledged_lossy must emit a UserWarning."""
    S, pi = _identity_S_pi()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        build_rate_matrix_unit_normalized(S, pi)
    assert len(caught) == 1
    assert issubclass(caught[0].category, UserWarning)
    msg = str(caught[0].message)
    assert 'build_Q_from_S_pi' in msg
    assert 'acknowledged_lossy' in msg


def test_silent_with_acknowledged_lossy():
    """acknowledged_lossy=True must suppress the warning."""
    S, pi = _identity_S_pi()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        build_rate_matrix_unit_normalized(S, pi, acknowledged_lossy=True)
    assert caught == []


def test_acknowledged_lossy_is_keyword_only():
    """acknowledged_lossy must be keyword-only — pass positionally fails."""
    S, pi = _identity_S_pi()
    with pytest.raises(TypeError):
        # Three positional args: function only accepts (S_exch, pi)
        # positionally; acknowledged_lossy must be a kwarg.
        build_rate_matrix_unit_normalized(S, pi, True)  # type: ignore


def test_unit_normalization_intact():
    """Math sanity: the rescaled Q has equilibrium mean rate 1."""
    S, pi = _identity_S_pi()
    Q = np.asarray(build_rate_matrix_unit_normalized(
        S, pi, acknowledged_lossy=True))
    pi_np = np.asarray(pi)
    mean_rate = -float((pi_np * np.diag(Q)).sum())
    assert mean_rate == pytest.approx(1.0, abs=1e-10)
