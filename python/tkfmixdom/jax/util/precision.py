"""Double precision for functions that promise it.

JAX computes in float32 unless ``jax_enable_x64`` is set. The commands and the
trainers set it, but a library caller may not. Functions that sum many
log-probabilities on the host, and return NumPy arrays or Python floats, use
this to give the same digits either way.
"""

import functools

import numpy as np

try:
    from jax import enable_x64
except ImportError:                                 # jax < 0.8
    from jax.experimental import enable_x64


def in_float64(fn):
    """Run ``fn`` with x64 on. Its inputs keep the dtype they come with, so it
    must cast what it wants in double precision with ``float64``. It must return
    NumPy or Python values: a float64 jax array does not survive outside."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with enable_x64(True):
            return fn(*args, **kwargs)
    return wrapped


def float64(*arrays):
    """Each argument as a float64 NumPy array, or the array itself if alone."""
    out = tuple(np.asarray(a, dtype=np.float64) for a in arrays)
    return out if len(out) > 1 else out[0]
