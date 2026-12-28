"""Inference-only cards for the two fitted models the release recommends.

Built from the release checkpoints by ``tkfmixdom.scripts.make_model_card``,
which drops the EM trace, the last E-step's sufficient statistics, the
sampler state, and ``dom_Qs``, which is the exact product of the stored
exchangeabilities and equilibria. ``tkfmixdom.cli.models`` reads them.
"""
