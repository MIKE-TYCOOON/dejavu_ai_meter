# python3 analyze_genre.py <dv9 results ipynb>
import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import sys, json, gzip, base64, re, numpy as np
sys.path.insert(0,'.')
def grab(fn, tag):
    nb=json.load(open(fn)); out={}
    for c in nb['cells']:
        for o in c.get('outputs',[]):
            txt=''.join(o.get('text','')) if isinstance(o.get('text',''),(list,str)) else ''
            for m in re.finditer(tag+r'\|([^|]+)\|(?:(\d+)\|)?([A-Za-z0-9+/=]{20,})',txt):
                out[(m.group(1),int(m.group(2)) if m.group(2) else None)]=json.loads(gzip.decompress(base64.b64decode(m.group(3))))
    return out
def pairs(b):
    b=np.array(b); return {'HC3':b[:1800].reshape(900,2),'M4':b[-1800:].reshape(900,2)}   # [:,0]=human, [:,1]=chatgpt
S7=grab(find_nb('dv7_dose_response_results.ipynb'),'SCORES'); S7s=grab(find_nb('dv7_dose_response_seed1_results.ipynb'),'SCORES')
S8=grab(find_nb('dv8_ai_meter_seed0_results.ipynb'),'SCORES'); S8s=grab(find_nb('dv8_ai_meter_seed1_results.ipynb'),'SCORES')
CTRL21={'dv7 mix000 s0':S7[('mix000',610)],'dv7 mix000b s0':S7[('mix000b',610)],'dv7 mix000 s1':S7s[('mix000',610)],
        'dv7 mix000b s1':S7s[('mix000b',610)],'dv8 cal000 s0':S8[('cal000',610)],'dv8s1 cal000 s1':S8s[('cal000',610)]}
CTRL25={'dv7 mix100 s0':S7[('mix100',610)],'dv7 mix100 s1':S7s[('mix100',610)]}
S9=grab(sys.argv[1],'SCORES'); G9=grab(sys.argv[1],'GENRE')
NEW={k[0]:v for k,v in S9.items() if k[1]==610}
print('new arms at step 610:', sorted(NEW))
if ('base',None) in G9:
    g=G9[('base',None)]; P21=np.array(g['P21']).reshape(24,24); P25=np.array(g['P25']).reshape(24,24)
    for nm,ax,lab in [('FORMAT',0,g['FN']),('TOPIC',1,g['TN'])]:
        a=P21.sum(ax); b=P25.sum(ax); print(f'\n{nm} token share web21 -> web25, TV {0.5*np.abs(a-b).sum():.3f}')
        for i in np.argsort(-np.abs(b-a))[:8]: print(f'  {lab[str(i)]:24s} {a[i]*100:5.1f}% -> {b[i]*100:5.1f}%')
    for k,v in G9.items():
        if k[0]!='base':
            v=np.array(v).reshape(24,24); tgt=P25 if k[0].startswith('web21') else P21
            print(f'  check {k[0]}: TV format {0.5*np.abs(v.sum(0)-tgt.sum(0)).sum():.4f} topic {0.5*np.abs(v.sum(1)-tgt.sum(1)).sum():.4f} joint {0.5*np.abs(v-tgt).sum():.4f}')
rng=np.random.default_rng(0); B=10000
for ds in ['HC3','M4']:
    print(f'\n===== {ds}: gap = BPB(human) - BPB(ChatGPT), step 610')
    def runs(d): return {k:pairs(v)[ds] for k,v in d.items()}
    c21=runs(CTRL21); c25=runs(CTRL25)
    arms={'rw21':[pairs(NEW[a])[ds] for a in ['rw21_s0','rw21_s1'] if a in NEW],'rw25':[pairs(NEW[a])[ds] for a in ['rw25_s0','rw25_s1'] if a in NEW]}
    gap=lambda p:(p[:,0]-p[:,1]).mean()
    for k,p in {**c21,**c25}.items(): print(f'  {k:16s} gap {gap(p):.4f}  human {p[:,0].mean():.4f}  gpt {p[:,1].mean():.4f}')
    for a,L in arms.items():
        for j,p in enumerate(L): print(f'  {a}_s{j:<11d} gap {gap(p):.4f}  human {p[:,0].mean():.4f}  gpt {p[:,1].mean():.4f}')
    g21=np.array([gap(p) for p in c21.values()]); sd_run=g21.std(ddof=1)
    G21=g21.mean(); G25=np.mean([gap(p) for p in c25.values()]); E=G25-G21
    print(f'  web21 mean {G21:.4f} (run SD {sd_run:.4f}, n={len(g21)}) | web25 mean {G25:.4f} | E = {E:+.4f}')
    # bootstrap over pairs + run-to-run noise (Normal(0, sd_run/sqrt(n)) on each group mean)
    all_runs=list(c21.values())+list(c25.values())+[p for L in arms.values() for p in L]
    D=np.stack([p[:,0]-p[:,1] for p in all_runs])  # runs x 900
    n21,n25=len(c21),len(c25); idx=rng.integers(0,900,(B,900))
    M=np.stack([D[:,i].mean(1) for i in idx])       # B x runs
    b21=M[:,:n21].mean(1)+rng.normal(0,sd_run/np.sqrt(n21),B); b25=M[:,n21:n21+n25].mean(1)+rng.normal(0,sd_run/np.sqrt(n25),B)
    off=n21+n25
    for a,L in arms.items():
        if not L: continue
        brw=M[:,off:off+len(L)].mean(1)+rng.normal(0,sd_run/np.sqrt(len(L)),B); off+=len(L)
        Grw=np.mean([gap(p) for p in L]); Rpt=(Grw-G21)/E; Rb=(brw-b21)/(b25-b21)
        dh=np.mean([p[:,0].mean() for p in L])-np.mean([p[:,0].mean() for p in c21.values()])
        dg=np.mean([p[:,1].mean() for p in L])-np.mean([p[:,1].mean() for p in c21.values()])
        name='R21 (share of the effect due to genre)' if a=='rw21' else 'R25 (web25 effect kept with the 2021 genre mix)'
        print(f'  {a}: gap {Grw:.4f}, Δgap vs web21 {Grw-G21:+.4f} | {name} = {Rpt:.2f} [{np.percentile(Rb,2.5):.2f}, {np.percentile(Rb,97.5):.2f}] | Δhuman {dh:+.4f} Δgpt {dg:+.4f}')
