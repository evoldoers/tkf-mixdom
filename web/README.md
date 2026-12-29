# The browser demo

A page that runs `tkf-wasm` and nothing else: TKF92 pairwise alignment with
posterior uncertainty, the GTR substitution kernel at any branch length, and
the progressive MEA decoder, all computed in the browser. No server does any
arithmetic, and there is no build system beyond `wasm-pack`.

## Running it

The compiled module is **not committed**, so the first step is to build it.

```sh
cd rust/tkf-wasm
wasm-pack build --target web --release --out-dir ../../web/pkg
cd ../../web
python3 -m http.server 8731
```

Then open <http://127.0.0.1:8731/>.

A plain `file://` open does not work: ES modules and `WebAssembly.instantiateStreaming`
both need an HTTP origin, and the `.wasm` has to arrive as `application/wasm`.
Any static server will do; the one above is the one with no install.

## Why `pkg/` is not in git

`wasm-pack` writes its own `.gitignore` into the output directory containing a
single `*`, so everything it generates is ignored whatever the repository's own
rules say. The root `.gitignore` names `web/pkg/` as well, so the intent does
not depend on a generated file surviving.

The consequence worth knowing: `git add web/` stages the page and silently
leaves out the module. A deploy that copies only what git tracks serves a page
that loads, fails in `init()`, and shows "The module failed to load" with the
real reason in the developer console. Anything that publishes this directory
has to run the `wasm-pack` step first.

## What each panel exercises

| Panel | API it drives |
|---|---|
| Align a pair | `PairModel.tkf92`, `SubstModel.lg08`, `align`, `viterbi`, `matchPosterior` |
| The substitution kernel | `SubstModel.transition`, `.eigenvalues`, `.meanRate`, `.size` |
| A progressive alignment | `PosteriorSet.addFrom`, `.consistency`, `.upgmaOrder`, `.progressiveMea`, `Msa.gapped` |

Two numbers in the kernel panel are there as assertions rather than as
information. Row sums report the worst departure from one, and the stationary
eigenvalue is exactly zero by construction; both hold to machine precision at
every `t` the slider reaches, and a departure means something is wrong.

## Choices in the figures that were measured, not assumed

**The alignment is shaded by uncertainty, `1 - p`, not by the posterior.**
Measured on the default pair, the posterior is above 0.99 in most matched
columns, and its median stays near 1 however far the two sequences are pushed
apart: with no indel nearby there is only one sensible way to line residues up.
A ramp over `[0, 1]` therefore paints every column alike. The uncertainty spans
about four decades over the same columns, so a log ramp over it separates them,
and where the alignment is doubtful is the thing a posterior tells you that the
Viterbi path does not.

**Both log ramps are fitted to the data, not to a fixed floor.** A fixed floor
at `1e-6` was tried first. `exp(Qt)` at `t = 0.4` runs from `2.2e-4` to `0.85`,
so two of the six decades held no data and every real entry landed in the
middle steps: the matrix rendered as one flat sheet of blue. Fitting the ends
to the matrix uses the whole ramp at every `t`, and the legend is labeled with
those ends.

**One hue throughout.** Three panels encode magnitude, and all three use the
same blue ramp with their own labeled legend. They are different quantities,
but they are all magnitudes, and a second hue would imply a distinction that is
not there.

## The prefilled sequences

Sequence X is human ubiquitin. Sequence Y was derived for this demo by
substituting about three residues in ten and deleting six; it is not a natural
sequence and the page says so. The parameters are this project's trained TKF92
fit on the Pfam train split, quoted in the repository README.
