"""Palettes for the rate maps, and their luminance.

The blue-white-red map is diverging: its two ends have the same
luminance and its middle is the lightest point, so a greyscale copy
sends high and low rates to the same grey and the midrange to white.
The imputed rate is a non-negative quantity with no meaningful center,
so a sequential map is the right replacement, and a sequential map with
monotone luminance survives greyscale conversion.
"""
import numpy as np, matplotlib
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap

DIVERGING=LinearSegmentedColormap.from_list(
    'bwr',[(0,'#0000ff'),(.5,'#ffffff'),(1,'#ff0000')])

NAMED={'bwr':DIVERGING,'viridis':colormaps['viridis'],
       'cividis':colormaps['cividis'],'magma_r':colormaps['magma_r'],
       'YlOrRd':colormaps['YlOrRd'],'YlGnBu':colormaps['YlGnBu'],
       'inferno_r':colormaps['inferno_r']}

def cmap(name):
    """A named map, or "name:lo:hi" for the sub-range [lo, hi] of one.

    Truncation is for the white page: a sequential map that runs all
    the way to white (or, reversed, to black) puts one end of the scale
    at the background color, so those residues read as absent rather
    than as slow or fast.
    """
    if ':' in name:
        base,lo,hi=name.split(':')
        c=NAMED[base];x=np.linspace(float(lo),float(hi),256)
        return LinearSegmentedColormap.from_list(name,c(x))
    return NAMED[name]

def luminance(name,n=64):
    """Rec. 709 relative luminance along the map, as greyscale sees it."""
    rgb=cmap(name)(np.linspace(0,1,n))[:,:3]
    lin=np.where(rgb<=0.04045,rgb/12.92,((rgb+0.055)/1.055)**2.4)
    return lin@np.array([0.2126,0.7152,0.0722])

def monotone(name):
    """(is it monotone, smallest step, total range) of the luminance."""
    y=luminance(name);d=np.diff(y)
    inc=(d>=-1e-3).all();dec=(d<=1e-3).all()
    return (inc or dec), float(np.abs(d).min()), float(y.max()-y.min())

def pymol_colors(cmd,name,n=17):
    """Define n PyMOL colors along the map; return the spectrum string."""
    cols=cmap(name)(np.linspace(0,1,n))[:,:3]
    names=[]
    for i,c in enumerate(cols):
        nm=f'pal{i:02d}';cmd.set_color(nm,[float(v) for v in c]);names.append(nm)
    return ' '.join(names)

if __name__=='__main__':
    print(f"{'palette':<10} {'monotone':>8} {'min step':>9} {'range':>7}")
    for k in list(NAMED)+['YlOrRd:0.18:1.0','viridis:0.0:0.86']:
        m,s,r=monotone(k);print(f'{k:<10} {str(m):>8} {s:9.4f} {r:7.3f}')
