"""The ``tkf`` command.

A curated interface over the training, preparation and alignment entry
points. Everything it does can also be done by calling the underlying
module directly; ``--print-command`` on any subcommand prints that call,
so the curated surface is never a dead end.

Nothing here imports JAX at import time, so ``tkf --help`` works in a base
install and reports which extra a command needs.
"""

from .main import main

__all__ = ["main"]
