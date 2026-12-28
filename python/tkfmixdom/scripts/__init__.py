"""Command-line entry points.

These were top-level scripts in ``python/`` until December 2026. They moved
into the package so that an installed wheel carries them: the ``tkf``
command dispatches to them, and each is still runnable directly, for
instance ``python -m tkfmixdom.scripts.train_pfam --help``.

Each module imports JAX at call time rather than at import time, so this
package can be imported in a base install.
"""
