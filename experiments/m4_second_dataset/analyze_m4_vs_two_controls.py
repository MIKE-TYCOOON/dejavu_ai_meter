# Δ vs the MEAN of the two 2021 points (mix000, mix000b), by domain, both steps, linear trend in dose
import json,gzip,base64,sys,collections,numpy as np,os
H=os.path.dirname(os.path.abspath(__file__)); SECOND=json.load(open(os.path.join(H,'m4_pairs.json'))); N_OLD=3390
S={}
for c in json.load(open(sys.argv[1]))['cells']:
    for o in c.get('outputs',[]):
        for l in ''.join(o.get('text',[])).splitlines():
            if l.startswith('SCORES|'):
                _,a,s,b=l.split('|',3); S[(a,int(s))]=json.loads(gzip.decompress(base64.b64decode(b)))
def P(b, lo, n, items):
    d=collections.defaultdict(dict)
    for h,x in zip(items,b[lo:lo+n]): d[h['pid']][h['group']]=x
    pid=sorted(d); return pid,np.array([d[p]['human'] for p in pid]),np.array([d[p][[k for k in d[p] if k!='human'][0]] for p in pid])
hcitems=[{'pid':i//2,'group':'human' if i%2==0 else 'gpt'} for i in range(1800)]
rng=np.random.default_rng(0)
def ci(x):
    i=rng.integers(0,len(x),(4000,len(x))); m=x[i].mean(1); return np.percentile(m,[2.5,97.5])
DOSE={'mix010':.1,'mix025':.25,'mix050':.5,'mix100':1.}
for ds,lo,n,items in [('M4',N_OLD,1800,SECOND),('HC3',0,1800,hcitems)]:
  for st in (305,610):
    pid,h0,g0=P(S[('mix000',st)],lo,n,items); _,h1,g1=P(S[('mix000b',st)],lo,n,items)
    hr,gr=(h0+h1)/2,(g0+g1)/2
    noise=(h1-g1)-(h0-g0)
    print(f'\n== {ds} step {st}: noise b−a Δgap {noise.mean():+.4f} {np.round(ci(noise),4)}; level noise human {np.mean(h1-h0):+.4f} gpt {np.mean(g1-g0):+.4f}')
    xs=[0,0];ys=[0,0]
    for a,f in DOSE.items():
        _,h,g=P(S[(a,st)],lo,n,items); dg=(h-g)-(hr-gr)
        line=f'{a}: Δgap {dg.mean():+.4f} {np.round(ci(dg),4)} | Δhuman {np.mean(h-hr):+.4f} | Δgpt {np.mean(g-gr):+.4f}'
        if ds=='M4':
            doms=np.array([p.split(':')[0].split('_')[0] for p in pid])
            line+=' | '+' '.join(f'{dm} {dg[doms==dm].mean():+.4f}{np.round(ci(dg[doms==dm]),3)}' for dm in ['arxiv','wikihow','wikipedia'])
        print(line); xs.append(f); ys.append(dg.mean())
    ys[0]=-(noise.mean())/2; ys[1]=noise.mean()/2
    print('slope Δgap per 100% web25 (OLS over 6 points):', round(np.polyfit(xs,ys,1)[0],4), ' corr', round(np.corrcoef(xs,ys)[0,1],3))
