#!/bin/sh
# Rebuild Figure 7 end to end. One optional argument: the directory holding
# the annotation JSONs (default ../../../python/experiments/figures/msa).
#
#   paint   rates from <job>_<model><suffix>.json into PDB B-factors
#   render  one PyMOL image per panel, recording the camera in config.json
#   labels  pixel anchors for the annotated regions, at that same camera
#   compose panels + colour bar + the spike rate-vs-position track
#
# Structure graphics by PyMOL (Schrodinger, LLC). Needs pymol on PATH and
# the mmCIF files named in config.json; fetch those with
#   python -c "from urllib.request import urlretrieve as u; \
#              u('https://files.rcsb.org/download/6ZGE.cif.gz','pdb2/6ZGE.cif.gz')"
# and likewise for 4HMG, 4TVP and 3J3Q.
set -e
cd "$(dirname "$0")"
MSA=${1:-$PWD/msa}
MODEL=$(python3 -c "import json;print(json.load(open('config.json'))['model'])")
SFX=$(python3 -c "import json;print(json.load(open('config.json'))['json_suffix'])")
KEY=$(python3 -c "import json;print(json.load(open('config.json'))['track_key'])")
JOBS=$(python3 -c "import json;c=json.load(open('config.json'));print(' '.join(c['panels']))")

echo "== paint"
MSA_DIR="$MSA" python3 paint.py "$MODEL" "$KEY" "$SFX" "$SFX" $JOBS

echo "== render"
for j in $JOBS; do STRUCTFIG_DIR="$PWD" pymol -cq render.py -- "$j"; done

echo "== label anchors"
for j in $JOBS; do STRUCTFIG_DIR="$PWD" pymol -cq labels.py -- "$j"; done

echo "== compose"
MSA_DIR="$MSA" python3 compose.py
echo "Figure written. Copy the PDF into molbiolevol-paper/paper1-baumwelch/figures/."
