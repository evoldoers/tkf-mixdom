"""The paper figure in a chosen palette, with a greyscale proof."""
import json,sys,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import os
import palettes,compose8
from compare_gray import grey
HERE=os.path.dirname(os.path.abspath(__file__))
CFG=json.load(open(os.path.join(HERE,'config.json')))
M=os.environ.get('MSA_DIR', os.path.join(HERE,'msa'))
if not M.endswith('/'): M+='/'
SFX=CFG['json_suffix']
P=[('spike','SARS-CoV-2 spike'),('ha','Influenza H3 hemagglutinin'),
   ('env','HIV-1 Env trimer')]

def figure(pal,model,hi,out,gs=False,title=None,track=False):
    tag=pal.replace(':','_')
    if track:
        import spike_track
        fig=plt.figure(figsize=(12,8.4),dpi=200,facecolor='w')
        ROW,CB,FOOT=(.470,.455),[.37,.390,.26,.015],.012
    else:
        fig=plt.figure(figsize=(12,6.6),dpi=200,facecolor='w')
        ROW,CB,FOOT=(.25,.60),[.36,.135,.28,.022],.035
    for k,(j,t) in enumerate(P):
        d=json.load(open(M+f'{j}_{model}{SFX}.json'))
        im,box,shape=compose8.crop(f'g_{j}_{tag}.png')
        if gs: im=grey(im)
        rect=[.013+.329*k,ROW[0],.315,ROW[1]]
        ax=fig.add_axes(rect);ax.imshow(im);ax.axis('off')
        try: lab=json.load(open(f'lab_{j}_{model}.json'))
        except FileNotFoundError: lab={}
        compose8.place(ax,lab,box,shape,
                       pinned=CFG['jobs'][j].get('label_slots'))
        fig.text(rect[0]+rect[2]/2,rect[1]+rect[3]+.018,t,ha='center',
                 va='bottom',fontsize=12.5)
        fig.text(rect[0]+rect[2]/2,rect[1]-.028,
                 f"{d['n_seqs']} sequences, {d['n_cols']} columns",
                 ha='center',va='top',fontsize=9,color='#555')
    cm=palettes.cmap(pal)
    if gs:                      # show the color bar as greyscale sees it
        y=palettes.luminance(pal,256)
        s=np.where(y<=0.0031308,y*12.92,1.055*y**(1/2.4)-0.055)
        cm=matplotlib.colors.ListedColormap(np.c_[s,s,s])
    cax=fig.add_axes(CB)
    cb=fig.colorbar(ScalarMappable(Normalize(0,hi),cm),cax=cax,
                    orientation='horizontal')
    cb.ax.tick_params(labelsize=9);cb.outline.set_linewidth(.5)
    cb.set_label('posterior mean indel rate per site',fontsize=10)
    if track:
        spike_track.draw(fig,[.075,.105,.885,.185],pal,hi)
    fig.text(.5,.988 if track else .955,title or 'Indel rates imputed from a multiple sequence '
             'alignment and phylogenetic tree',ha='center',va='center',fontsize=15)
    fig.text(.5,FOOT,'Each residue is colored by the within-domain indel rate '
             f'averaged over the posterior domain assignment, under MixDom-{model}.',
             ha='center',va='center',fontsize=8.5,color='#444')
    fig.savefig(out,facecolor='w');print(out)

if __name__=='__main__':
    # The paper's figure. Pass --palettes to compare the alternatives
    # instead, each with the greyscale proof beside it.
    if '--palettes' in sys.argv:
        for pal,nm in [('YlOrRd:0.18:1.0','warm'),('YlGnBu','cool'),
                       ('viridis:0.0:0.86','viridis')]:
            figure(pal,CFG['model'],CFG['colorbar_hi'],f'panels_{nm}.png')
            figure(pal,CFG['model'],CFG['colorbar_hi'],
                   f'panels_{nm}_grey.png',gs=True,
                   title='The same figure as a greyscale printer renders it')
    else:
        figure(CFG['palette'],CFG['model'],CFG['colorbar_hi'],
               'mixdom_structures.pdf',track=True)
        figure(CFG['palette'],CFG['model'],CFG['colorbar_hi'],
               'mixdom_structures_grey.png',gs=True,track=True,
               title='The same figure as a greyscale printer renders it')
