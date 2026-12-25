"""One figure per palette, plus a greyscale copy of each, side by side."""
import json,sys,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from PIL import Image
import palettes, compose8
M='/private/tmp/claude-501/s/638967404201/scratchpad/msa/'
P=[('spike','SARS-CoV-2 spike'),('ha','Influenza H3 hemagglutinin'),
   ('env','HIV-1 Env trimer')]

def grey(im):
    """Rec. 709 luminance, the conversion a greyscale printer applies."""
    a=np.asarray(im.convert('RGB'),dtype=float)/255.0
    lin=np.where(a<=0.04045,a/12.92,((a+0.055)/1.055)**2.4)
    y=lin@np.array([0.2126,0.7152,0.0722])
    out=np.where(y<=0.0031308,y*12.92,1.055*y**(1/2.4)-0.055)
    return Image.fromarray((np.clip(out,0,1)*255).astype('uint8')).convert('RGB')

def row(fig,y,h,pal,tag,gs):
    for k,(j,t) in enumerate(P):
        pt=pal.replace(':','_')
        f=f'g_{j}_{pt}.png' if pal!='bwr' else f'p_{j}_d5f1_tl.png'
        im,box,shape=compose8.crop(f)
        if gs: im=grey(im)
        ax=fig.add_axes([.085+.30*k,y,.29,h]);ax.imshow(im);ax.axis('off')
        if y>.5: fig.text(.085+.30*k+.145,y+h+.004,t,ha='center',va='bottom',fontsize=10)
    fig.text(.075,y+h/2,tag,ha='right',va='center',fontsize=10,rotation=90)

def figure(pal,out,title):
    fig=plt.figure(figsize=(11,7.6),dpi=200,facecolor='w')
    row(fig,.515,.40,pal,'color',False)
    row(fig,.110,.40,pal,'greyscale',True)
    cax=fig.add_axes([.37,.058,.26,.018])
    cb=fig.colorbar(ScalarMappable(Normalize(0,0.28),palettes.cmap(pal)),
                    cax=cax,orientation='horizontal')
    cb.ax.tick_params(labelsize=8);cb.outline.set_linewidth(.5)
    cb.set_label('posterior mean indel rate per site',fontsize=9)
    fig.text(.5,.965,title,ha='center',va='center',fontsize=13)
    fig.savefig(out,facecolor='w');print(out)

if __name__=='__main__':
    for pal,nm in [('bwr','blue-white-red (the current figure)'),
                   ('viridis','viridis'),('YlOrRd','yellow-orange-red'),
                   ('YlGnBu','yellow-green-blue'),
                   ('YlOrRd:0.18:1.0','yellow-orange-red, pale end trimmed'),
                   ('viridis:0.0:0.86','viridis, bright end trimmed')]:
        mono,step,rng=palettes.monotone(pal)
        t=(f'{nm}: luminance {"monotone" if mono else "NOT monotone"}, '
           f'range {rng:.2f}')
        figure(pal,f"gray_{pal.replace(':','_')}.png",t)
