"""Render one painted structure, and record the camera so the next run matches.

    pymol -cq render.py -- <job> [out.png]

Reads config.json for the palette, spectrum range, image size and camera.
When a job's "view_matrix" is null the camera is derived from PyMOL's
orient plus the job's "turns"; the resulting 18-float matrix is then
written back into config.json, so every later run reproduces the same
viewpoint exactly rather than depending on orient, which shifts when the
structure or its selection changes.

Pass --reorient to ignore a stored matrix and derive the camera afresh.

Structure graphics by PyMOL (Schrodinger, LLC), originally written by
Warren L. DeLano.
"""
import json
import os
import sys

from pymol import cmd

# PyMOL's script runner rebinds __file__ to the pymol package, so the
# directory is taken from the environment when run.sh exports it, and is
# put on the import path because the script is not run as a module.
HERE = (os.environ.get('STRUCTFIG_DIR')
        or os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(HERE, 'config.json')
sys.path.insert(0, HERE)

import palettes

argv = [a for a in sys.argv[1:] if a != '--']
reorient = '--reorient' in argv
argv = [a for a in argv if a != '--reorient']
job = argv[0]
cfg = json.load(open(CFG))
spec_job = cfg['jobs'][job]
out = argv[1] if len(argv) > 1 else (
    'g_%s_%s.png' % (job, cfg['palette'].replace(':', '_')))

cmd.bg_color('white')
cmd.set('ray_opaque_background', 1)
cmd.set('antialias', 2)
cmd.set('ambient', 0.26)
cmd.set('ray_shadow', 0)
cmd.set('spec_reflect', 0.08)

cmd.load('ms_%s_%s%s.pdb' % (job, cfg['model'], cfg['json_suffix']), 's')
cmd.remove('solvent or inorganic or hydrogens')
cmd.hide('everything')
if job == 'env':
    cmd.remove('polymer and b < -0.5')
if job == 'capsid':
    cmd.remove('not name CA')
    cmd.show('spheres')
    cmd.set('sphere_scale', 4.6)
    cmd.set('ray_shadow', 1)
else:
    cmd.show('cartoon', 'polymer')

try:
    spectrum = palettes.pymol_colors(cmd, cfg['palette'])
except KeyError:
    spectrum = cfg['palette']          # a PyMOL built-in name
cmd.spectrum('b', spectrum, 'b > -0.5',
             cfg['spectrum_lo'], cfg['spectrum_hi'])
cmd.color('grey65', 'polymer.protein and b < -0.5')

stored = spec_job.get('view_matrix')
if stored and not reorient:
    cmd.set_view(stored)
else:
    cmd.orient('polymer' if job != 'capsid' else 'all')
    for op in spec_job.get('turns') or []:
        if op and op[0] in 'xyz':
            cmd.turn(op[0], float(op[1:]))
    cmd.zoom('all', 3)
    spec_job['view_matrix'] = [round(v, 6) for v in cmd.get_view()]
    json.dump(cfg, open(CFG, 'w'), indent=2)
    print('recorded view_matrix for %s in config.json' % job, flush=True)

size = int(spec_job['size'])
cmd.ray(size, size)
cmd.png(out, dpi=300)
print('wrote', out, flush=True)
