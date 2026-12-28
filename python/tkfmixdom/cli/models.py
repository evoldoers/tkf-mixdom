"""Loading the fitted models the CLI can use.

Two are built into the wheel as inference-only cards: the training state a
checkpoint carries exists to resume a fit, and is dropped by
``tkfmixdom.scripts.make_model_card``. Any other checkpoint is loaded from
a path.

Nothing here imports JAX; a card is numpy arrays and a JSON config string.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

# Built-in cards, and why you would pick each. The dNf1 series differs only
# in how many domain types it has. Held-out likelihood improves with N all
# the way to five; alignment accuracy plateaus at two. So the ends of the
# series are recommended for different things, and the middle interpolates.
#
# val and test are log-likelihood per sequence pair, conditioned on the
# alignment path, on the validation split (116,640 pairs) and the
# clan-disjoint test split (213,930 pairs). They come from the table in the
# results/paper1-mixdom-2026-12-23 release, not from the cards: the val
# fields of these checkpoints were never populated.
BUILTIN = {
    "d2f1": ("two domain types. Released for alignment: accuracy plateaus "
             "here and this is the cheapest model on the plateau.",
             -719.84, -727.34),
    "d3f1": ("three domain types. On the accuracy plateau, and ahead of "
             "d2f1 on held-out likelihood.",
             -718.02, -726.42),
    "d4f1": ("four domain types. Within 0.12 nats of d5f1 on validation "
             "and tied with it on test.",
             -716.64, -725.57),
    "d5f1": ("five domain types. For visualizing imputed rates: best "
             "held-out likelihood of the series, widest range of "
             "within-domain rates.",
             -716.52, -725.57),
}

_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "models")


@dataclass
class Model:
    """A fitted model, in the form the alignment code wants."""
    name: str
    kind: str                      # 'tkf92' or 'mixdom'
    ins_rate: float
    del_rate: float
    ext: float
    Q: object = None
    pi: object = None
    mixdom_params: dict = None
    n_dom: int = 0                 # the DP sizes its state space from these,
    n_frag: int = 0                # and its defaults are not this model's
    dom_Qs: object = None          # derived, for reporting; the DP rebuilds its own
    config: dict = field(default_factory=dict)
    source: str = ""


def builtin_names():
    """The built-in cards actually present in this install."""
    return {n: entry[0] for n, entry in BUILTIN.items()
            if os.path.exists(os.path.join(_MODELS_DIR, f"{n}.npz"))}


def _resolve(name):
    """A built-in name or a filesystem path, to a path."""
    if os.path.sep in name or name.endswith(".npz"):
        if not os.path.exists(name):
            raise SystemExit(f"{name}: no such file")
        return name
    path = os.path.join(_MODELS_DIR, f"{name}.npz")
    if not os.path.exists(path):
        have = ", ".join(builtin_names()) or "none"
        raise SystemExit(
            f"unknown model {name!r}. Built in: {have}. "
            f"Other fits are attached to the results releases of the "
            f"repository; pass a path to one.")
    return path


def reconstruct_Q(S_exch, pis):
    """Generators from exchangeabilities and equilibria.

    The cards do not store ``dom_Qs``: it is exactly this product, so
    storing it would be storing the same numbers twice.
    """
    import numpy as np
    Q = np.empty_like(S_exch)
    for k in range(S_exch.shape[0]):
        R = S_exch[k] * pis[k][None, :]
        np.fill_diagonal(R, 0.0)
        np.fill_diagonal(R, -R.sum(axis=1))
        Q[k] = R
    return Q


def load_model(name):
    import numpy as np
    path = _resolve(name)
    d = np.load(path, allow_pickle=True)

    cfg = {}
    if "_config" in d.files:
        try:
            cfg = json.loads(str(d["_config"]))
        except (ValueError, TypeError):
            cfg = {}

    if "dom_S_exch" not in d.files:
        raise SystemExit(
            f"{path}: not a MixDom model (no dom_S_exch). "
            f"TKF92 and MixFrag fits are consumed by the training entry "
            f"points, not by `tkf align`.")

    dom_Qs = d["dom_Qs"] if "dom_Qs" in d.files else reconstruct_Q(d["dom_S_exch"], d["dom_pis"])

    # The keys are the ones the pairwise-posterior code reads, which are not
    # the names a checkpoint stores: 'S_exch' and 'pi' there are the
    # per-domain arrays, and the class distribution loses its underscore.
    mixdom_params = {
        "main_ins": float(d["main_ins"]),
        "main_del": float(d["main_del"]),
        "dom_ins": np.asarray(d["dom_ins"]),
        "dom_del": np.asarray(d["dom_del"]),
        "dom_weights": np.asarray(d["dom_weights"]),
        "S_exch": np.asarray(d["dom_S_exch"]),
        "pi": np.asarray(d["dom_pis"]),
        "class_S_exch": np.asarray(d["class_S_exch"]),
        "class_pi": np.asarray(d["class_pis"]),
        "class_dist": np.asarray(d["classdist"]),
        "ext_rates": np.asarray(d["ext_rates"]),
        "frag_weights": np.asarray(d["frag_weights"]),
    }

    return Model(
        name=os.path.basename(path).replace(".npz", ""),
        kind="mixdom",
        ins_rate=float(d["main_ins"]),
        del_rate=float(d["main_del"]),
        ext=float(np.asarray(d["ext_rates"]).ravel()[0]),
        Q=dom_Qs[0], pi=np.asarray(d["dom_pis"])[0],
        mixdom_params=mixdom_params,
        n_dom=int(np.asarray(d["dom_weights"]).shape[0]),
        n_frag=int(np.asarray(d["frag_weights"]).reshape(
            np.asarray(d["dom_weights"]).shape[0], -1).shape[1]),
        dom_Qs=dom_Qs,
        config=cfg,
        source=path,
    )


def describe(model):
    """A readable summary, for `tkf models show`."""
    import numpy as np
    p = model.mixdom_params
    n_dom = len(p["dom_weights"])
    dom_Qs = model.dom_Qs if model.dom_Qs is not None else reconstruct_Q(p["S_exch"], p["pi"])
    lines = [
        f"{model.name}  ({model.kind}, {n_dom} domain type"
        f"{'s' if n_dom != 1 else ''})",
        f"  source            {model.source}",
        f"  top-level rates   insertion {p['main_ins']:.6f}, "
        f"deletion {p['main_del']:.6f}",
        "",
        f"  {'domain':>8s} {'weight':>9s} {'insertion':>11s} {'deletion':>10s}"
        f" {'extension':>11s} {'exp. rate':>10s}",
    ]
    rates = [-float(np.sum(p["pi"][k] * np.diag(dom_Qs[k])))
             for k in range(n_dom)]
    ext = np.asarray(p["ext_rates"]).reshape(n_dom, -1)
    for k in range(n_dom):
        lines.append(
            f"  {k:>8d} {p['dom_weights'][k]:>9.4f} {p['dom_ins'][k]:>11.6f}"
            f" {p['dom_del'][k]:>10.6f} {ext[k][0]:>11.4f} {rates[k]:>10.4f}")
    if model.config:
        keep = {k: model.config[k] for k in ("n_dom", "n_frag", "n_iter", "method")
                if k in model.config}
        lines += ["", "  fit               " + ", ".join(f"{k}={v}" for k, v in keep.items())]
    lines += ["", "  Substitution generators are not stored: they are the exact",
              "  product of the exchangeabilities and the equilibria.",
              f"  Card holds {n_dom} domain and {len(p['class_pi'])} class "
              f"exchangeability matrices."]
    return "\n".join(lines)
