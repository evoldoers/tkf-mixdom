# LaTeX source

This directory holds **The TKF-MixDom White Paper**, the technical
reference for the models and algorithms this repository implements.

```bash
./build.sh            # pdflatex, bibtex, pdflatex x2; reports refs and labels
./build.sh --quick    # one pass, for checking a local edit
./build.sh --clean
```

The driver is `tkf-mixdom-whitepaper.tex`. Everything else here is a
fragment it `\input`s, and no fragment builds on its own: each opens at
`\section` level with no preamble of its own.

## What the document covers

Three sections, divided by what the latent structure is.

1. **BDI and TKF foundations.** The finite-state CTMC, the linear
   birth-death-immigration process, TKF91 and TKF92, their
   endpoint-conditioned sufficient statistics in closed form, the
   removable singularity at λ=μ, and the General Geometric Indel model.
2. **EM, composite likelihoods, and variational inference.** The
   closed-form substitution and indel M-steps, stochastic-variational
   Baum-Welch with its convergence analysis, cherry-count distillation,
   and the tree-level inference algorithms.
3. **Recursive TKF.** MixFrag, MixDom and its exact M-step by chain
   restoration, the distillations of MixDom, and the
   grammar-elaboration rules with four worked examples.

A closing section maps each algorithm onto the module implementing it,
and says which parts are specification rather than working code.

## Naming, and why there is only one document

There were once two papers here, one on TKF and one on MixDom. They were
condensed into the supplement of the TKF-DP paper in the `tkf-dp`
repository, which left this repository with fragments and no document of
its own: they referred to "the paper" and "the supplement" meaning
something built elsewhere.

In December 2026 that supplement was split. Everything not about the TKF
Dirichlet process moved here and became this white paper; the TKF-DP
material stayed there. Both are published at
[tkfdp.net](https://tkfdp.net). The name "The TKF-MixDom White Paper"
was chosen to collide with neither of the two original papers nor with
the supplement. Nothing in this directory is a draft of a journal
submission.

`tkf-dp` still pins this repository as a submodule, for the code. It no
longer `\input`s any LaTeX from it.

## Other documents

- `misc/` — working notes, not part of the white paper. Most build on
  their own. Not published.
- `holmes2005/` — a detailed version of the proof of the integral
  equations of the earlier TKF91 EM algorithm, with symbolic and
  numerical checks of each identity.
- `orphaned/` — fragments reachable only from the two deleted paper
  drivers, kept for reference and not part of any build. See
  `orphaned/README.md`.
- `pending-style-edits.md` — headings and captions that break a rule in
  the writing-style guide, with a proposed replacement for each, left
  unapplied by choice.
