import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import json,base64,gzip,re,numpy as np
nb=json.load(open(find_nb('dv7_dose_response_results.ipynb')))
S={}
for c in nb['cells']:
  for o in c.get('outputs',[]):
    t=o.get('text','');t=''.join(t) if isinstance(t,list) else (t or '')
    for m in re.finditer(r'SCORES\|([^|]+)\|(\d+)\|([A-Za-z0-9+/=]+)',t):
      S[(m.group(1),int(m.group(2)))]=np.array(json.loads(gzip.decompress(base64.b64decode(m.group(3)))),float)
rng=np.random.default_rng(5); B=[rng.integers(0,900,900) for _ in range(2000)]
F={'mix000':0,'mix000b':0,'mix010':10,'mix025':25,'mix050':50,'mix100':100}
def get(arm,st,ds):
  x=S[(arm,st)]; return (x[:1800] if ds=='HC3' else x[3390:5190]).reshape(900,2)
res={}
for ds in ['HC3','M4']:
  for st in [305,610]:
    ref=(get('mix000',st,ds)+get('mix000b',st,ds))/2
    print(f'\n== {ds} step {st} (vs mean of two 0% points) ==')
    for a,f in F.items():
      X=get(a,st,ds)-ref; dg=X[:,0]-X[:,1]
      ci=lambda d:(np.percentile([d[b].mean() for b in B],2.5),np.percentile([d[b].mean() for b in B],97.5))
      lo,hi=ci(dg); res[(ds,st,a)]=(f,dg.mean(),lo,hi,X[:,1].mean(),X[:,0].mean())
      print(f'  {a:8s} {f:3d}%  dgap {dg.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  dgpt {X[:,1].mean():+.4f}  dhuman {X[:,0].mean():+.4f}')
    # shape: fraction of full effect
    full=res[(ds,st,'mix100')][1]
    print('   share of 100% effect:',' '.join(f"{a}:{res[(ds,st,a)][1]/full*100:.0f}%" for a in ['mix010','mix025','mix050']))
    # linear vs concave fit through origin on points 10,25,50,100
    f=np.array([10,25,50,100])/100; y=np.array([res[(ds,st,a)][1] for a in ['mix010','mix025','mix050','mix100']])
    for nm,g in [('linear',f),('sqrt',np.sqrt(f)),('log1p(10f)/log11',np.log1p(10*f)/np.log(11))]:
      k=(g@y)/(g@g); r=y-k*g; print(f'   fit {nm:18s} k={k:+.4f} SSE={np.sum(r**2)*1e6:.2f}e-6')
    # noise floor
    d0=(get('mix000',st,ds)-get('mix000b',st,ds)); print(f'   noise 0% a-b dgap {(d0[:,0]-d0[:,1]).mean():+.4f}')
# base M4 and code
b=S[('base',0)]; m=b[3390:5190].reshape(900,2); print('\nbase M4 gap',(m[:,0]-m[:,1]).mean())
json.dump({f'{k[0]}|{k[1]}|{k[2]}':v for k,v in res.items()},open('dose_res.json','w'))
