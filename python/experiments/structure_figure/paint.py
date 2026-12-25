"""Write imputed per-residue rates into structure B-factors.

Config-driven; see config.json and README.md in this directory.
CLI: paint.py <model> <track key> <json suffix> <out suffix> [jobs...]
Map per-residue MSA posteriors onto structures and write B-factors."""
import json,os,subprocess,sys,tempfile
import numpy as np,gemmi
HERE=os.path.dirname(os.path.abspath(__file__))
CFG=json.load(open(os.path.join(HERE,'config.json')))
M=os.environ.get('MSA_DIR', os.path.join(HERE,'msa'))
if not M.endswith('/'): M+='/'
def mafft_pair(a,b):
    with tempfile.NamedTemporaryFile('w',suffix='.fa',delete=False) as f:
        f.write(f'>a\n{a}\n>b\n{b}\n');p=f.name
    out=subprocess.run(['mafft','--localpair','--maxiterate','100','--anysymbol','--quiet',p],
                       capture_output=True,text=True).stdout
    os.unlink(p);seqs=[];cur=None
    for ln in out.split('\n'):
        if ln.startswith('>'): seqs.append('');cur=len(seqs)-1
        elif cur is not None: seqs[cur]+=ln.strip()
    return seqs[0].upper(),seqs[1].upper()
def transfer(qseq,qval,eseq,min_id=.45,min_cov=.5):
    """Map values indexed by qseq onto eseq positions; -1 where unmapped."""
    A,B=mafft_pair(qseq,eseq);qi=ei=0;out=np.full(len(eseq),-1.);n=m=0
    for u,v in zip(A,B):
        if u!='-' and v!='-':
            out[ei]=qval[qi];n+=1;m+=(u==v)
        qi+=u!='-';ei+=v!='-'
    idn=m/max(n,1)
    ok=(idn>=min_id) and (n>=min_cov*len(eseq))
    return (out,idn,n) if ok else (np.full(len(eseq),-1.),idn,0)
def paint(cif,out,tracks,assembly=False,by='entity',qseq=None,qval=None):
    s=gemmi.read_structure(cif);s.setup_entities()
    if assembly and s.assemblies:
        s.transform_to_assembly(s.assemblies[0].name,gemmi.HowToNameCopiedChain.AddNumber)
        s.setup_entities()
    ent={}
    for ch in s[0]:
        for sub in ch.subchains():
            e=s.get_entity_of(sub)
            if e is not None: ent[sub.subchain_id()]=e.name
    n=0
    for ch in s[0]:
        for r in ch:
            v=-1.
            if by=='auth':
                i=r.seqid.num
                if r.name not in ('NAG','BMA','MAN','FUC','HOH') and 1<=i<=len(qval) and qval[i-1]>=0: v=float(qval[i-1]);n+=1
            else:
                t=tracks.get(ent.get(r.subchain,''))
                if t is not None and 1<=r.label_seq<=len(t) and t[r.label_seq-1]>=0: v=float(t[r.label_seq-1]);n+=1
            for a in r: a.b_iso=v
    s.setup_entities();s.write_minimal_pdb(out);print(' ',out,'painted',n,flush=True)
JOBS={k: dict(v) for k, v in CFG['jobs'].items()}

# CLI: msapaint2.py <model> <track key> <json suffix> <out suffix> [jobs...]
mdl,key,jsfx,osfx=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4]
jsfx='' if jsfx=='-' else jsfx
osfx='' if osfx=='-' else osfx
only=sys.argv[5:] or list(JOBS)
for name in only:
    j=JOBS[name];d=json.load(open(M+f'{name}_{mdl}{jsfx}.json'))
    if key not in d:
        print(f'{name}: no track {key!r} in {name}_{mdl}{jsfx}.json',flush=True);continue
    qseq=''.join(open(M+f'{name}.fa').read().split('\n')[1])
    qval=np.array(d[key])
    assert len(qseq)==len(qval),(name,len(qseq),len(qval))
    print(f'{name} {mdl}{jsfx} {key} {len(qseq)} res, {qval.min():.4f}-{qval.max():.4f}',flush=True)
    out=f'ms_{name}_{mdl}{osfx}.pdb'
    if j.get('by')=='auth':
        paint(j['cif'],out,{},by='auth',qval=qval);continue
    s=gemmi.read_structure(j['cif']);s.setup_entities()
    tracks={}
    for e in s.entities:
        if e.entity_type.name!='Polymer': continue
        es=gemmi.one_letter_code(e.full_sequence).upper()
        if len(es)<40: continue
        t,idn,n=transfer(qseq,qval,es)
        if n: tracks[e.name]=t
        print(f'   entity {e.name} len {len(es)} identity {idn:.2f} mapped {n}',flush=True)
    paint(j['cif'],out,tracks,assembly=j.get('assembly',False))
