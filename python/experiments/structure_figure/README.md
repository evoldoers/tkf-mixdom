# Figure 7: indel rates imputed onto structures

Rebuilds the structure panels and the rate-vs-position track of
`molbiolevol-paper/paper1-baumwelch/figures/mixdom_structures.pdf`.

`./run.sh [msa-dir]` runs the whole chain. Everything that decides what the
figure looks like lives in `config.json`: the model, the annotation-JSON
suffix, the track key, the palette, the spectrum range, the per-job mmCIF
source, image size and the camera.

## The chain

1. **`paint.py`** reads `<job>_<model><suffix>.json` from the annotation
   tool (`experiments/msa_indel_posterior.py --toplevel`) and writes the
   per-residue rate into the B-factor column of `ms_<job>_<model><suffix>.pdb`,
   transferring the query track onto each structure's own sequence by
   pairwise alignment.
2. **`render.py`** paints and ray-traces one panel per job under PyMOL.
3. **`compose.py`** lays the panels out with a colour bar and the track.

## The camera

This is the part that was not reproducible the first time and is the reason
this directory exists. `render.py` prefers a stored 18-float
`view_matrix` per job. When that field is null it falls back to PyMOL's
`orient` plus the job's `turns`, then writes the resulting matrix back into
`config.json`. So the first run after a change records the camera and every
run after that reproduces it exactly, which `orient` alone does not, since
it moves whenever the structure or the selection changes. `--reorient`
forces a fresh derivation.

## Secondary structure

`extract_ss.py <cif> <chain> <out.json>` pulls helix and strand spans
out of the depositor's `_struct_conf` and `_struct_sheet_range` records
and writes them to `<job>_ss.json`, which `spike_track.py` draws as a
cartoon beneath the rate curve: helices as coils, strands as arrows.
Author numbering is used, because that is the track's x axis. For spike
it is Wuhan-Hu-1 numbering, checked against D614, K417 and N501. The
spans are committed, so redrawing the figure needs no mmCIF.

## Requirements, and what bites

`paint.py` needs `gemmi` and `mafft`; `render.py` needs `pymol` on PATH.

PyMOL's script runner rebinds `__file__` to the pymol package, so
`render.py` takes its own directory from `STRUCTFIG_DIR`, which `run.sh`
exports, and puts it on `sys.path` so `palettes` imports. Running
`pymol -cq render.py` without that variable fails looking for
`config.json` inside the pymol package.

If Homebrew will not install PyMOL because a dependency has no bottle
for the platform and starts a source build, the pymol bottle itself may
still be in `~/Library/Caches/Homebrew/downloads`. PyMOL's `_cmd`
extension links only libpng, freetype, glew and netcdf at run time, not
boost, so an unrelocated bottle can be made to work by rewriting the
`@@HOMEBREW_PREFIX@@` placeholders in its Mach-O load commands with
`install_name_tool` and re-signing with `codesign -f -s -`.

`track_key` must name a per-residue track in the annotation JSON, which
is `indel`. `column_rate` is per alignment column and is longer, so
`paint.py` stops on a length assertion rather than mapping it wrongly.

## Inputs not kept here

The mmCIF files (about 55 MB) are public and are not committed; `run.sh`
gives the fetch command. The annotation JSONs come from
`msa_indel_posterior.py` and are not committed either.

## Credit

Structure graphics use PyMOL (Schrodinger, LLC), originally written by
Warren L. DeLano. Cite it in anything that uses these figures.
