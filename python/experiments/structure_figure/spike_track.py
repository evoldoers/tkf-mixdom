"""The spike rate track, drawn along the protein under the structures.

The x axis is position in the spike protein itself, in Wuhan-Hu-1
numbering, so the annotated regions can be read straight off it and the
track lines up with the structure above. Residues the structure does not
resolve, the furin cleavage insertion among them, are still plotted: the
rate comes from the alignment, not from the model of the crystal.
"""
import json, os, numpy as np, matplotlib
_HERE=os.path.dirname(os.path.abspath(__file__))
_CFG=json.load(open(os.path.join(_HERE,'config.json')))
matplotlib.use('Agg')
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
import palettes
M = os.environ.get('MSA_DIR', os.path.join(_HERE,'msa')) + '/'
# (label, residue ranges in spike numbering)
REGIONS = [('NTD antigenic supersite', [(14, 26), (140, 158), (245, 264)]),
           ('Receptor-binding motif', [(438, 506)]),
           ('Furin cleavage insertion', [(681, 685)])]


def draw(fig, rect, pal, hi, job=None, model=None, suffix=None):
    job = job or _CFG['track_job']
    model = model or _CFG['model']
    suffix = _CFG['json_suffix'] if suffix is None else suffix
    d = json.load(open(M + f'{job}_{model}{suffix}.json'))
    r = np.asarray(d['indel'])
    x = np.arange(1, len(r) + 1)
    cm = palettes.cmap(pal); nm = Normalize(0, hi)

    ss = _load_ss(job)
    if ss:
        h_ss, gap = 0.042, 0.010
        ax = fig.add_axes([rect[0], rect[1] + h_ss + gap, rect[2],
                           rect[3] - h_ss - gap])
        sax = fig.add_axes([rect[0], rect[1], rect[2], h_ss])
    else:
        ax, sax = fig.add_axes(rect), None
    pts = np.array([x, r]).T.reshape(-1, 1, 2)
    seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(seg, cmap=cm, norm=nm, linewidths=1.0)
    lc.set_array(np.minimum(r[:-1], r[1:])); ax.add_collection(lc)
    ax.set_xlim(1, len(r)); ax.set_ylim(0, hi * 1.06)
    ax.set_ylabel('indel rate', fontsize=9)
    ax.tick_params(labelsize=8)
    if sax is not None:
        ax.set_xticklabels([])
        _draw_ss(sax, ss, len(r))
        sax.set_xlabel('residue in SARS-CoV-2 spike', fontsize=9)
    else:
        ax.set_xlabel('residue in SARS-CoV-2 spike', fontsize=9)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for name, spans in REGIONS:
        for a, b in spans:
            ax.axvspan(a, b + 1, color='#cfd8e3', alpha=.75, lw=0, zorder=0)
        mid = 0.5 * (spans[0][0] + spans[-1][1])
        ax.annotate(name, xy=(mid, hi * 1.02), xytext=(mid, hi * 1.22),
                    ha='center', va='bottom', fontsize=8.5, color='#222',
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', lw=.7, color='#888'))
    return ax


def _load_ss(job):
    """Helix and strand spans, author numbering; empty when not extracted."""
    path = os.path.join(_HERE, f'{job}_ss.json')
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return []


def _draw_ss(ax, ss, n):
    """A cartoon strip: helices as coils, strands as arrows.

    Orients the reader along the sequence, so a rate peak can be read as
    falling in a loop or in a secondary-structure element. Spans come from
    the depositor's records in the mmCIF (`extract_ss.py`), in the same
    author numbering as the x axis. Drawn in two greys, so the strip
    orients the reader without competing with the rate color it sits
    under.
    """
    ax.set_xlim(1, n)
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([])
    ax.tick_params(labelsize=8)
    for s in ('top', 'left', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.plot([1, n], [0, 0], lw=0.8, color='#b0b0b0', zorder=1,
            solid_capstyle='butt')
    head = max(4.0, n * 0.006)          # arrowhead length, in residues
    bb = ax.get_position()
    px = ax.figure.get_figwidth() * ax.figure.dpi * bb.width
    for d in ss:
        a, b = d['beg'], min(d['end'], n)
        if b < a:
            continue
        if d['kind'] == 'helix':
            # A coil, drawn as a sine whose period is set in display space
            # so the turns stay resolvable however long the protein is.
            turn = max(3.0, 7.0 * n / px)
            u = np.linspace(a, b, max(int((b - a) / 0.25) + 2, 8))
            y = 0.88 * np.sin(2 * np.pi * (u - a) / turn)
            ax.plot(u, y, lw=2.3, color='w', solid_capstyle='round',
                    zorder=3)
            ax.plot(u, y, lw=1.3, color='#a3a3a3', solid_capstyle='round',
                    zorder=4)
        else:
            tip = b
            body = max(a, b - head)
            ax.add_patch(Polygon(
                [(a, -0.40), (body, -0.40), (body, -0.78), (tip, 0.0),
                 (body, 0.78), (body, 0.40), (a, 0.40)],
                closed=True, linewidth=0.4, edgecolor='#8e8e8e',
                facecolor='#bdbdbd', zorder=3))
