"""TKF-family models of sequence evolution, with closed-form Baum-Welch.

Importing this package does not import JAX. See `tkfmixdom._jaxdep` for
where the boundary runs and how it is enforced.
"""

from ._jaxdep import have_jax, require_jax

__all__ = ["have_jax", "require_jax", "__version__"]

__version__ = "0.1.1"
