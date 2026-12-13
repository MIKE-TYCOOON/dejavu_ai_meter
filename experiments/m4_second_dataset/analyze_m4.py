# Analysis of M4 (second dataset) from the dv7 notebook with outputs. Run: python3 analyze_m4.py dv7_results.ipynb
import json, gzip, base64, sys, collections, random, os
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
SECOND=json.load(open(os.path.join(HERE,'m4_pairs.json')))
N_OLD=1800+1590
nb=json.load(open(sys.argv[1]))
S={}
for c in nb['cells']:
    for o in c.get('outputs',[]):
        txt=''.join(o.get('text',[])) if 'text' in o else ''
        for line in txt.splitlines():
            if line.startswith('SCORES|'):
                _,arm,step,b=line.split('|',3); S[(arm,int(step))]=json.loads(gzip.decompress(base64.b64decode(b)))
            if line.startswith('CONTAM M4'): print(line)
final={}
for (arm,step) in S: final[arm]=max(final.get(arm,0),step)
def pairs(b):
    m4=b[N_OLD:N_OLD+len(SECOND)]; d=collections.defaultdict(dict)
    for h,x in zip(SECOND,m4): d[h['pid']][h['group']]=x
    pid=sorted(d); return pid, np.array([d[p]['human'] for p in pid]), np.array([d[p]['chatgpt'] for p in pid])
def hc3(b):
    d=collections.defaultdict(dict)
    hc=b[:1800]
    for i,x in enumerate(hc): d[i//2]['human' if i%2==0 else 'gpt']=x
    return np.mean([v['human']-v['gpt'] for v in d.values()])
rng=np.random.default_rng(0)
def boot(x, B=5000):
    idx=rng.integers(0,len(x),(B,len(x))); m=x[idx].mean(1); return np.percentile(m,[2.5,97.5])
print('\narm | step | M4 human | M4 gpt | M4 gap | HC3 gap')
for arm in sorted(final, key=lambda a:(a!='base',a)):
    st=final[arm]; pid,h,g=pairs(S[(arm,st)])
    print(f'{arm} | {st} | {h.mean():.4f} | {g.mean():.4f} | {np.mean(h-g):+.4f} | {hc3(S[(arm,st)]):+.4f}')
ref='mix000' if 'mix000' in final else None
if ref:
    pid,h0,g0=pairs(S[(ref,final[ref])])
    print(f'\nΔ vs {ref} (paired bootstrap over 900 M4 pairs, 95% CI):')
    for arm in sorted(final):
        if arm in (ref,'base'): continue
        _,h,g=pairs(S[(arm,final[arm])])
        dg=(h-g)-(h0-g0); dh=h-h0; dc=g-g0
        print(f'{arm}: Δgap {dg.mean():+.4f} {np.round(boot(dg),4)} | Δhuman {dh.mean():+.4f} | Δgpt {dc.mean():+.4f} {np.round(boot(dc),4)}')
    # by domain
    print('\nΔgap by domain (last point vs mix000):')
    for arm in sorted(final):
        if arm in (ref,'base'): continue
        _,h,g=pairs(S[(arm,final[arm])]); dg=(h-g)-(h0-g0)
        doms=[p.split(':')[0] for p in pid]
        print(arm, {dm: round(float(np.mean([x for x,d in zip(dg,doms) if d==dm])),4) for dm in sorted(set(doms))})
