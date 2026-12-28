# Pending style edits to the tkf/ headings and captions

Fourteen headings and captions in `tkf/*.tex` break one of the rules in
`~/dotfiles/claude/WRITING_STYLE.md`. They were found by a sweep on
2026-12-26 and left unapplied by choice. Line numbers drift, so each
entry quotes the current text; grep for that rather than trusting the
number.

Two further hits from the same sweep were applied to
`molbiolevol-paper/paper1-baumwelch/mbe_paper1.tex` (the table caption
at `tab:models` and the history-sampler figure caption), wrapped in
`\gramold`/`\gramnew`, which print nothing and their argument
respectively.

## The comma-hinged tail

"The X, [subclause]", where the comma invites a trailing phrase that
carries little and exists for cadence. Delete the tail, or state it
without the hinge.

| File | Current | Proposed |
| --- | --- | --- |
| `toplevel-composition.tex` | `\paragraph{Stage one, links to domains.}` | `\paragraph{Links to domains.}` |
| `toplevel-composition.tex` | `\paragraph{Stage two, links to fragments.}` | `\paragraph{Links to fragments.}` |
| `toplevel-composition.tex` | `\paragraph{Empty domains, and their elimination.}` | `\paragraph{Eliminating empty domains.}` |
| `toplevel-composition.tex` | `\paragraph{When the elimination may be skipped, and by how much.}` | `\paragraph{When the elimination may be skipped.}` |
| `algebraic-distillation.tex` | `Classes: emission-mixture diversity, decoupled from structure` | `Classes: emission-mixture diversity decoupled from structure` |
| `frontmatter-mixdom.tex` | `The new evolutionary models produce more accurate sequence alignments than earlier models, and are comparable to leading MSA methods optimized for accuracy` | Two sentences, or cut to the first clause. The tail also borrows its subject from the first clause. |
| `frontmatter-tkf.tex` | `BP-cumulant n\_trans counts (y-axis) vs oracle truth counts (x-axis), per WFST transition $(i, j)$, log-log.` | `Per-transition BP-cumulant n\_trans counts (y-axis) against oracle truth counts (x-axis) on log-log axes.` |
| `frontmatter-tkf.tex` | `Fitted $C = 10$ mixture-of-sites components on $5{,}000$ Pfam cherries, sorted by weight.` | `Fitted $C = 10$ mixture-of-sites components on $5{,}000$ Pfam cherries in order of weight.` |
| `frontmatter-tkf.tex` | `FSA alignment accuracy on BAliBASE 3 and OXBench, single TKF92 vs.\ $K = 20$ mixture vs.\ progressive aligners.` | `FSA alignment accuracy of single TKF92, a $K = 20$ mixture and progressive aligners on BAliBASE 3 and OXBench.` |
| `composition-renormalization-detailed.tex` | `The GGI$\to$TKF92 flow in the $(\delrate,\ext)$ plane, for three GGI shapes` | `The GGI$\to$TKF92 flow in the $(\delrate,\ext)$ plane for three GGI shapes` |

The first four also carry placeholder index labels ("Stage one", "Stage
two"), which the style guide rules out on their own.

## Other constructions, found while looking at the same headings

| File | Current | Rule it breaks | Proposed |
| --- | --- | --- | --- |
| `algebraic-distillation.tex` | `Domain types are drawn i.i.d., not as a Markov chain` | negative dyad | `Domain types are drawn i.i.d. rather than as a Markov chain` |
| `body-maraschino-main.tex` | `\paragraph{Why CherryML, not Maraschino.}` | negative dyad | `\paragraph{Why CherryML rather than Maraschino.}` |
| `composition-renormalization-detailed.tex` | `What runs, what it costs, and what is universal` | rhetorical triad, plus a dangling "it" | `Cost and universality of the computations` |
| `composition-renormalization.tex` | `Empirically, all three drift modestly; \texorpdfstring{$\fragext$}{r} moves most` | hedge opener | `All three drift modestly; \texorpdfstring{$\fragext$}{r} moves most` |

## Looked at and left alone

- `algebraic-distillation.tex`, `\paragraph{Lossy in distribution,
  injective in parameters.}` is a balanced pair of independent
  predicates, not a dependent tail.
- `toplevel-composition.tex`, `\section{TKF91 on a Tree: Build, Expand,
  Apply, Analyse}` is a serial list that mirrors the section's four
  parts.
- `mbe_paper1.tex`, `\subsection{Sampling the latent indel history:
  dating the living, raising the dead}` is a metaphor the authors chose.

Of the 76 comma-bearing headings and captions in `tkf/*.tex` and
`mbe_paper1.tex`, the rest are serial lists, commas inside math,
parameter lists in figure captions, or thousands separators, and need no
change.
