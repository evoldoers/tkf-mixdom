"""Composite panels: imputed indel rate, with labelled regions."""
import json,sys,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.cm import ScalarMappable
from PIL import Image
M='/private/tmp/claude-501/s/638967404201/scratchpad/msa/'
CM=LinearSegmentedColormap.from_list('b',[(0,'#0000ff'),(.5,'#ffffff'),(1,'#ff0000')])
AGECM=LinearSegmentedColormap.from_list('a',[(0,'#1a9850'),(.5,'#f7f7f7'),(1,'#762a83')])
SLOTS=[(.01,.985,'left','top'),(.99,.985,'right','top'),
       (.01,.55,'left','center'),(.99,.55,'right','center'),
       (.01,.015,'left','bottom'),(.99,.015,'right','bottom')]

def wrap(name):
    """Break a label into two lines so corner slots do not collide."""
    w=name.split()
    if len(w)<2: return name
    best=min(range(1,len(w)),key=lambda i:abs(len(' '.join(w[:i]))-len(' '.join(w[i:]))))
    return ' '.join(w[:best])+'\n'+' '.join(w[best:])

def crop(f,pad=10):
    im=Image.open(f).convert('RGB');a=np.asarray(im);m=(a<246).any(2);ys,xs=np.where(m)
    box=(max(xs.min()-pad,0),max(ys.min()-pad,0),
         min(xs.max()+pad,a.shape[1]),min(ys.max()+pad,a.shape[0]))
    return im.crop(box),box,a.shape

SLOTNAMES={'top left':0,'top right':1,'left':2,'right':3,
           'bottom left':4,'bottom right':5}

def place(ax,labels,box,shape,fs=8.5,pinned=None):
    """Draw each label at its pinned slot, else the nearest free one.

    Nearest-free-slot is greedy and takes the labels largest first, so
    which label lands where can flip when the camera moves or a region
    becomes more visible. `pinned` (config.json's per-job `label_slots`)
    names the slot outright and is honoured first, which is what keeps a
    panel's labels where the reader last saw them.
    """
    H,W=shape[0],shape[1]
    pinned=pinned or {}
    items=[]
    for name,d in labels.items():
        x=(d['fx']*W-box[0])/(box[2]-box[0])
        y=1.0-(d['fy']*H-box[1])/(box[3]-box[1])
        if -0.05<x<1.05 and -0.05<y<1.05: items.append((d['pixels'],name,x,y))
    free=list(SLOTS)
    order=sorted(items,reverse=True)
    chosen={}
    for _,name,_x,_y in order:
        key=pinned.get(name)
        if key is None: continue
        if key not in SLOTNAMES:
            raise KeyError(f'label_slots: unknown slot {key!r} for {name!r}; '
                           f'use one of {sorted(SLOTNAMES)}')
        s=SLOTS[SLOTNAMES[key]]
        if s in free: free.remove(s);chosen[name]=s
    for _,name,x,y in order:
        if name in chosen: sx,sy,ha,va=chosen[name]
        else:
            sx,sy,ha,va=min(free,key=lambda s:(s[0]-x)**2+(s[1]-y)**2)
            free.remove((sx,sy,ha,va))
        ax.annotate(wrap(name),xy=(x,y),xycoords='axes fraction',
                    xytext=(sx,sy),textcoords='axes fraction',
                    ha=ha,va=va,fontsize=fs,color='#222',linespacing=1.15,
                    bbox=dict(fc='white',ec='none',alpha=.78,pad=1.4),
                    arrowprops=dict(arrowstyle='-',lw=.8,color='#555',
                                    shrinkA=1,shrinkB=1,
                                    connectionstyle='arc3,rad=0.12'))

def panel(fig,rect,job,model,title,sub=None,labels=True,suffix=''):
    im,box,shape=crop(f'p_{job}_{model}{suffix}.png')
    ax=fig.add_axes(rect);ax.imshow(im);ax.axis('off')
    if labels:
        try: lab=json.load(open(f'lab_{job}_{model}.json'))
        except FileNotFoundError: lab={}
        place(ax,lab,box,shape)
    fig.text(rect[0]+rect[2]/2,rect[1]+rect[3]+.018,title,ha='center',
             va='bottom',fontsize=12.5)
    if sub:
        fig.text(rect[0]+rect[2]/2,rect[1]-.028,sub,ha='center',va='top',
                 fontsize=9,color='#555')
    return ax

def rate_figure(model,hi,out,tl=False):
    P=[('spike','SARS-CoV-2 spike'),('ha','Influenza H3 hemagglutinin'),
       ('env','HIV-1 Env trimer')]
    sfx='_tl' if tl else ''
    fig=plt.figure(figsize=(12,6.6),dpi=200,facecolor='w')
    for k,(j,t) in enumerate(P):
        d=json.load(open(M+f'{j}_{model}{sfx}.json'))
        sub=f"{d['n_seqs']} sequences, {d['n_cols']} columns"
        panel(fig,[.013+.329*k,.25,.315,.60],j,model,t,sub,suffix=sfx)
    cax=fig.add_axes([.36,.135,.28,.022])
    cb=fig.colorbar(ScalarMappable(Normalize(0,hi),CM),cax=cax,orientation='horizontal')
    cb.ax.tick_params(labelsize=9);cb.outline.set_linewidth(.5)
    cb.set_label('posterior mean indel rate per site',fontsize=10)
    fig.text(.5,.955,'Indel rates imputed from a multiple sequence alignment '
             'and phylogenetic tree',ha='center',va='center',fontsize=15)
    fig.text(.5,.035,'Each residue is colored by the within-domain indel rate '
             f'averaged over the posterior domain assignment, under MixDom-{model}.',
             ha='center',va='center',fontsize=8.5,color='#444')
    fig.savefig(out,facecolor='w');print(out)

if __name__=='__main__':
    rate_figure(sys.argv[1],float(sys.argv[2]),sys.argv[3],
                tl=len(sys.argv)>4 and sys.argv[4]=='tl')
