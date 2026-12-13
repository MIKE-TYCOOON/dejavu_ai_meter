# python3 analyze_filter.py <dv10 results ipynb or saved stdout .txt>   (prereg: PREREG_filter.md)
import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import sys, json, gzip, base64, re, numpy as np
def text_of(fn):
    if fn.endswith('.txt'): return open(fn).read()
    nb=json.load(open(fn)); out=[]
    for c in nb['cells']:
        for o in c.get('outputs',[]):
            t=o.get('text','')
            out.append(''.join(t) if isinstance(t,list) else t)
    return '\n'.join(out)
def grab(txt, tag='SCORES'):
    out={}
    for m in re.finditer(tag+r'\|([^|\n]+)\|(?:(\d+)\|)?([A-Za-z0-9+/=]{20,})',txt):
        out[(m.group(1),int(m.group(2)) if m.group(2) else None)]=json.loads(gzip.decompress(base64.b64decode(m.group(3))))
    return out
N_HC3, N_CODE, N_M4, N_H21, N_H25 = 1800, 1590, 1800, 500, 500
def parts(b):
    b=np.array(b,dtype=float); o=N_HC3+N_CODE
    d={'HC3':b[:N_HC3].reshape(900,2),'M4':b[o:o+N_M4].reshape(900,2)}   # [:,0]=human, [:,1]=chatgpt
    if len(b)>=o+N_M4+N_H21+N_H25: d['web21held']=b[o+N_M4:o+N_M4+N_H21]; d['web25held']=b[o+N_M4+N_H21:]
    return d
old=lambda fn: grab(text_of(find_nb(fn)))
S7=old('dv7_dose_response_results.ipynb'); S7s=old('dv7_dose_response_seed1_results.ipynb')
S8=old('dv8_ai_meter_seed0_results.ipynb'); S8s=old('dv8_ai_meter_seed1_results.ipynb')
C21=[parts(x) for x in [S7[('mix000',610)],S7[('mix000b',610)],S7s[('mix000',610)],S7s[('mix000b',610)],S8[('cal000',610)],S8s[('cal000',610)]]]
C25=[parts(x) for x in [S7[('mix100',610)],S7s[('mix100',610)]]]
txt=text_of(sys.argv[1]); S=grab(txt)
STEP=max([k[1] for k in S if k[0][:2] in ('r_','f_','d_')], default=610)   # 610 in the real run
NEW={k[0]:parts(v) for k,v in S.items() if k[1]==STEP and k[0][:2] in ('r_','f_','d_')}
print(f'arms at step {STEP}:', sorted(NEW))
for l in txt.split('\n'):
    if l.startswith('DIAG ') or l.startswith('remove ') or l.startswith('clusters') or 'ARM FAIL' in l: print(' ',l)
gap=lambda p:(p[:,0]-p[:,1]).mean()
Hm=lambda d:(d['HC3'][:,0].mean()+d['M4'][:,0].mean())/2
arms={k:[NEW[a] for a in sorted(NEW) if a.startswith(k+'_')] for k in 'rfd'}
rng=np.random.default_rng(0); B=10000
idx=rng.integers(0,900,(B,900))
def boot_gap(L, ds):  # B bootstrap means of gap over a group of runs (shared pair indices)
    D=np.stack([p[ds][:,0]-p[ds][:,1] for p in L]); return np.stack([D[:,i].mean(1) for i in idx]).mean(1)
j2=rng.integers(0,900,(B,900))
def boot_h(L):  # H = (mean HC3 human + mean M4 human)/2, bootstrap over texts within each dataset
    a=np.stack([p['HC3'][:,0] for p in L]); b=np.stack([p['M4'][:,0] for p in L])
    return (np.stack([a[:,i].mean(1) for i in idx]).mean(1)+np.stack([b[:,i].mean(1) for i in j2]).mean(1))/2, None
res={}
for ds in ['HC3','M4']:
    g21=np.array([gap(p[ds]) for p in C21]); sd=g21.std(ddof=1); G21=g21.mean(); G25=np.mean([gap(p[ds]) for p in C25])
    print(f'\n===== {ds}: gap human-ChatGPT, step {STEP} | web21 {G21:.4f} (SD {sd:.4f}, n=6) | web25 {G25:.4f} | E={G25-G21:+.4f}')
    for k,L in arms.items():
        for j,p in enumerate(L): print(f'  {k}_s{j}: gap {gap(p[ds]):.4f} human {p[ds][:,0].mean():.4f} gpt {p[ds][:,1].mean():.4f}')
    if not arms['r']: continue
    Gr=np.mean([gap(p[ds]) for p in arms['r']]); br=boot_gap(arms['r'],ds)+rng.normal(0,sd/np.sqrt(len(arms['r'])),B)
    b21=boot_gap(C21,ds)+rng.normal(0,sd/np.sqrt(6),B)
    print(f'  r (random 25%) gap {Gr:.4f}  vs earlier web25 {G25:.4f} (should match within ~{sd:.3f})')
    for k in 'fd':
        if not arms[k]: continue
        Gk=np.mean([gap(p[ds]) for p in arms[k]]); bk=boot_gap(arms[k],ds)+rng.normal(0,sd/np.sqrt(len(arms[k])),B)
        Rpt=(Gr-Gk)/(Gr-G21); Rb=(br-bk)/(br-b21)
        dh=np.mean([p[ds][:,0].mean() for p in arms[k]])-np.mean([p[ds][:,0].mean() for p in arms['r']])
        dg=np.mean([p[ds][:,1].mean() for p in arms[k]])-np.mean([p[ds][:,1].mean() for p in arms['r']])
        res[(k,ds)]=(Rpt,np.percentile(Rb,2.5),np.percentile(Rb,97.5))
        print(f'  {k}: gap {Gk:.4f} | R (share of rollback to web21) = {Rpt:.2f} [{res[(k,ds)][1]:.2f}, {res[(k,ds)][2]:.2f}] | vs r: Δhuman {dh:+.4f} Δgpt {dg:+.4f}')
# ---- (b) human BPB ----
h21=np.array([Hm(p) for p in C21]); sd_h_old=h21.std(ddof=1)
seed_sd=[np.std([Hm(p) for p in L],ddof=1) for L in arms.values() if len(L)>=2]
sd_h=max([sd_h_old]+seed_sd)
print(f'\n===== (b) H = mean BPB(human) HC3+M4. Run-to-run noise: SD of earlier web21 {sd_h_old:.4f}, SD between seeds here {[round(x,4) for x in seed_sd]} → using {sd_h:.4f}')
for k,L in arms.items():
    for j,p in enumerate(L):
        extra=f" | web21-held {p['web21held'].mean():.4f} web25-held {p['web25held'].mean():.4f}" if 'web21held' in p else ''
        print(f'  {k}_s{j}: H {Hm(p):.4f}{extra}')
dH={}
if arms['r']:
    hr,_=boot_h(arms['r'])
    for k in 'fd':
        if not arms[k]: continue
        hk,_=boot_h(arms[k]); pt=np.mean([Hm(p) for p in arms[k]])-np.mean([Hm(p) for p in arms['r']])
        noise=rng.normal(0, sd_h*np.sqrt(1/len(arms[k])+1/len(arms['r'])), B)
        d=hk-hr+noise; dH[k]=(pt,np.percentile(d,2.5),np.percentile(d,97.5))
        w21=np.mean([p['web21held'].mean() for p in arms[k]])-np.mean([p['web21held'].mean() for p in arms['r']])
        w25=np.mean([p['web25held'].mean() for p in arms[k]])-np.mean([p['web25held'].mean() for p in arms['r']])
        print(f'  ΔH {k} − r = {pt:+.4f} [{dH[k][1]:+.4f}, {dH[k][2]:+.4f}] | web21-held {w21:+.4f} (may be a "head start" for f) | web25-held {w25:+.4f} (cost of the filter)')
# ---- verdict per prereg ----
print('\n===== VERDICT (prereg)')
for k,name in [('f','ours'),('d','det')]:
    if (k,'HC3') not in res or k not in dH: print(f'  {name}: no data'); continue
    R1,R2=res[(k,'HC3')][0],res[(k,'M4')][0]; pt,lo,hi=dH[k]
    if R1>=0.5 and R2>=0.5 and hi<0: v='GO'
    elif (R1<0.25 and R2<0.25) or lo>0: v='NO-GO'
    elif R1>=0.5 and R2>=0.5: v='"just a filter" (rollback yes, no visible benefit for human text)'
    else: v='unclear (more seeds needed)'
    print(f'  {name}: R HC3 {R1:.2f}, M4 {R2:.2f}; ΔH {pt:+.4f} [{lo:+.4f},{hi:+.4f}] → {v}')
if ('f','HC3') in res and ('d','HC3') in res:
    print(f"  ours − det: ΔR HC3 {res[('f','HC3')][0]-res[('d','HC3')][0]:+.2f}, M4 {res[('f','M4')][0]-res[('d','M4')][0]:+.2f}; ΔH(f)−ΔH(d) {dH['f'][0]-dH['d'][0]:+.4f}")
