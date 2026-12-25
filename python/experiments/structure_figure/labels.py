"""Pixel anchors for labelled regions, by rendering a mask at the panel's view.

Rather than projecting coordinates by hand, this renders the same scene
with the region in black and everything else white, and takes the
centroid of the dark pixels. That anchors the label on the part of the
region the reader can actually see, and it cannot drift out of step with
the panel, since the view is set up by the same code.
"""
import json,os,sys
import numpy as np
from pymol import cmd
from PIL import Image

REGIONS={
 'spike':[('NTD antigenic supersite','resi 14-26+140-158+245-264',list('ABC')),
          ('Receptor-binding motif','resi 438-506',list('ABC'))],
 'ha':[('Antigenic site A','resi 140-146',list('ACE')),
       ('Antigenic site B','resi 155-164+187-198',list('ACE'))],
 'env':[('V1/V2 loops','resi 126-196',list('123')),
        ('V3 loop','resi 296-331',list('123')),
        ('V4 loop','resi 385-418',list('123'))],
}
# Config-driven, like render.py, and reading the SAME stored camera, so a
# label anchor cannot drift out of step with the panel it sits on.
#     pymol -cq labels.py -- <job>
HERE = (os.environ.get('STRUCTFIG_DIR')
        or os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
CFG = json.load(open(os.path.join(HERE, 'config.json')))
job = [a for a in sys.argv[1:] if a != '--'][0]
spec_job = CFG['jobs'][job]
m = CFG['model'] + CFG['json_suffix']
size = spec_job['size']
view = '_'.join(spec_job.get('turns') or [])
cmd.bg_color('white');cmd.set('ray_opaque_background',1);cmd.set('antialias',0)
cmd.set('ambient',1.0);cmd.set('specular',0);cmd.set('ray_shadow',0);cmd.set('direct',1.0)
cmd.load(f'ms_{job}_{m}.pdb','s');cmd.remove('solvent or inorganic or hydrogens')
cmd.hide('everything')
if job=='env': cmd.remove('polymer and b < -0.5')
cmd.show('cartoon','polymer')
stored=spec_job.get('view_matrix')
if stored:
    cmd.set_view(stored)
else:
    cmd.orient('polymer')
    for op in view.split('_'):
        if op and op[0] in 'xyz': cmd.turn(op[0],float(op[1:]))
    cmd.zoom('all',3)
out={}
for name,sel,chains in REGIONS.get(job,[]):
    best=None
    for ch in chains:
        cmd.color('white','all')
        n=cmd.count_atoms(f'chain {ch} and {sel}')
        if not n: continue
        cmd.color('black',f'chain {ch} and {sel}')
        cmd.ray(size,size);cmd.png('/tmp/_mask.png',dpi=72)
        a=np.asarray(Image.open('/tmp/_mask.png').convert('L'))
        ys,xs=np.where(a<110)
        if xs.size==0: continue
        if best is None or xs.size>best[0]:
            best=(xs.size,float(xs.mean())/a.shape[1],float(ys.mean())/a.shape[0],ch)
    if best is None:
        print(f'  {job}: {name}: not visible',flush=True);continue
    out[name]=dict(fx=best[1],fy=best[2],pixels=int(best[0]),chain=best[3])
    print(f'  {job}: {name}: chain {best[3]}, {best[0]} px at '
          f'({best[1]:.3f}, {best[2]:.3f})',flush=True)
json.dump(out,open(os.path.join(HERE,f'lab_{job}_{CFG["model"]}.json'),'w'),indent=1)
