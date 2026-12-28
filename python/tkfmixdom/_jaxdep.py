"""The JAX boundary.

Base `tkfmixdom` installs without JAX. About half the package needs no
JAX at all: the exact sufficient-statistic restoration, the partition
reconstruction, the transducer and recognizer code, the distance-tree
builders, the metrics and the I/O all run on numpy. The other half, which
includes every differentiable dynamic program and every trainer, needs it.

Modules on the JAX side call `require_jax` at import, so a base install
fails with a message naming the extra to install rather than with a bare
`ModuleNotFoundError` from somewhere inside the import graph.

The directory layout does not mark the boundary. `tkfmixdom.jax` holds 55
modules that import no JAX, and `tkfmixdom.util` sits outside that
subpackage and imports none either. Renaming would break every experiment
script and every test import for no functional gain, so the boundary is
marked by this call and enforced by
`tests/level1_smoke/test_import_boundary.py`, which imports every
JAX-free module in a subprocess with `jax` masked.
"""

from __future__ import annotations

import importlib.util

__all__ = ["have_jax", "require_jax"]

_EXTRA_HINT = (
    "pip install 'tkfmixdom[jax]'   # CPU\n"
    "pip install 'tkfmixdom[cuda]'  # NVIDIA GPU"
)


def have_jax() -> bool:
    """True if JAX can be imported, without importing it."""
    try:
        return importlib.util.find_spec("jax") is not None
    except (ImportError, ValueError):
        return False


def require_jax(feature: str) -> None:
    """Raise a directed ImportError if JAX is absent.

    Args:
        feature: what the caller needs JAX for, named so the message says
            which part of the package the user reached.
    """
    if have_jax():
        return
    raise ImportError(
        f"{feature} needs JAX, which the base tkfmixdom install omits "
        f"because the CUDA wheels are large and are useless without an "
        f"NVIDIA GPU. Install one of:\n\n{_EXTRA_HINT}\n"
    )
