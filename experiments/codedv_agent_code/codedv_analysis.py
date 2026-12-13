import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import json, gzip, base64, re, numpy as np
nb=json.load(open(find_nb('codedv_results_in_dv8s1.ipynb')))
def outtxt(i):
    t=''
    for o in nb['cells'][i].get('outputs',[]):
        x=o.get('text',''); t+=''.join(x) if isinstance(x,list) else x
    return t
S={}
for l in outtxt(11).splitlines():
    if l.startswith('SCORES|'):
        _,arm,step,b=l.split('|',3); S[(arm,int(step))]=np.array(json.loads(gzip.decompress(base64.b64decode(b))))
src=''.join(nb['cells'][9]['source']) if isinstance(nb['cells'][9]['source'],list) else nb['cells'][9]['source']
blob=src.split("DATA_B64 = '",1)[1].split("'",1)[0]
R=[json.loads(l) for l in gzip.decompress(base64.b64decode(blob)).decode().splitlines()]
g=np.array([r['group'] for r in R]); repo=np.array([r['repo'] for r in R]); repos=sorted(set(repo))
def feats(t):
    L=t.split('\n'); n=len(L)
    return [np.log(len(t)), sum(1 for x in L if re.match(r'\s*(#|//|\*|/\*|""")',x))/n, int(bool(re.search(r'\b(test|assert|expect|describe\(|it\()',t))),
            int('"""' in t or '/**' in t), int(not L[0][:1].isspace() and L[0].strip()!=''), np.log(len(t)/n), sum(ord(c)>127 for c in t)/len(t),
            int(bool(re.search(r'^\s*(def |import |from \S+ import)',t,re.M))), int(bool(re.search(r'\b(const|let|interface|=>)\b',t)))]
X=np.array([feats(r['text']) for r in R],float)
def resid(y):
    yd=y.copy(); Xd=X.copy()
    for rp in repos:
        m=repo==rp; yd[m]-=y[m].mean(); Xd[m]-=X[m].mean(0)
    fit=(g!='A'); beta,*_=np.linalg.lstsq(np.column_stack([Xd[fit],np.ones(fit.sum())]), yd[fit], rcond=None)
    return y-np.column_stack([X,np.ones(len(y))])@beta
def rgap(x): return np.array([x[(repo==rp)&(g=='H')].mean()-x[(repo==rp)&(g=='A')].mean() for rp in repos])
rng=np.random.default_rng(0)
def boot(v,B=5000):
    i=rng.integers(0,len(v),(B,len(v))); b=v[i].mean(1); return v.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
for step in [305,610]:
    print(f'\n=== step {step}')
    for adj in [False,True]:
        f=(lambda a: rgap(resid(S[(a,step)]))) if adj else (lambda a: rgap(S[(a,step)]))
        ref=(f('code_c0')+f('code_c0b'))/2; noise=np.abs((f('code_c0b')-f('code_c0')).mean())
        d30=boot(f('code_ag30')-ref); d10=boot(f('code_ag10')-ref)
        print(f"{'form-adjusted' if adj else 'raw':13s} gap c0 {f('code_c0').mean():+.4f} c0b {f('code_c0b').mean():+.4f} ag10 {f('code_ag10').mean():+.4f} ag30 {f('code_ag30').mean():+.4f} | noise {noise:.4f}")
        print(f"   Δgap ag30 {d30[0]:+.4f} [{d30[1]:+.4f},{d30[2]:+.4f}]   Δgap ag10 {d10[0]:+.4f} [{d10[1]:+.4f},{d10[2]:+.4f}]")
    # group-level change ag30 vs c0 (same code21 base): which groups get easier
    for grp in 'AHO':
        m=g==grp; print(f'   Δbpb {grp} ag30-c0 {(S[("code_ag30",step)][m]-S[("code_c0",step)][m]).mean():+.4f}  ag10-c0 {(S[("code_ag10",step)][m]-S[("code_c0",step)][m]).mean():+.4f}')
# by agent of eval repo
ag={r['repo']:r.get('agent','') for r in R if r['group']=='A'}
cl=np.array([ag.get(rp,'')=='claude' for rp in repos])
d=rgap(resid(S[('code_ag30',610)]))-(rgap(resid(S[('code_c0',610)]))+rgap(resid(S[('code_c0b',610)])))/2
print('\nform-adj Δgap ag30 by eval-repo agent: claude', round(d[cl].mean(),4), len(cl[cl]), '| other (codex/copilot/...)', round(d[~cl].mean(),4), (~cl).sum())
print('other agents breakdown:', sorted(set(ag[rp] for rp in np.array(repos)[~cl])))
