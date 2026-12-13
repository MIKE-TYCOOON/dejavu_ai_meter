import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import json,base64,gzip,re,numpy as np
def load(f):
  S={}
  for c in json.load(open(find_nb(f)))['cells']:
    for o in c.get('outputs',[]):
      t=o.get('text','');t=''.join(t) if isinstance(t,list) else (t or '')
      for m in re.finditer(r'SCORES\|([^|]+)\|(\d+)\|([A-Za-z0-9+/=]+)',t):
        S[(m.group(1),int(m.group(2)))]=np.array(json.loads(gzip.decompress(base64.b64decode(m.group(3)))),float)
  return S
SD={0:load('dv7_dose_response_results.ipynb'),1:load('dv7s1_dose_response_seed1_results.ipynb')}
print({s:len(v) for s,v in SD.items()})
A=['mix000b','mix010','mix025','mix050','mix100']; F=np.array([0,10,25,50,100])
def g(S,a,ds,st=610):
  x=S[(a,st)]; return (x[:1800] if ds=='HC3' else x[3390:5190]).reshape(900,2)
out={}
for ds in ['HC3','M4']:
  print(f'\n== {ds} step 610: effect vs same-seed mix000 ==')
  for meas in ['dgap','logratio']:
    rows=[]
    for s in [0,1]:
      r0=g(SD[s],'mix000',ds)
      m0=(r0[:,0]-r0[:,1]) if meas=='dgap' else np.log(r0[:,0]/r0[:,1])
      v=[]
      for a in A:
        x=g(SD[s],a,ds); m=(x[:,0]-x[:,1]) if meas=='dgap' else np.log(x[:,0]/x[:,1]); v.append((m-m0).mean())
      rows.append(v)
    R=np.array(rows); out[(ds,meas)]=R
    print(f' {meas:8s} '+' | '.join(f'{a}: s0 {R[0,i]:+.4f} s1 {R[1,i]:+.4f} mean {R[:,i].mean():+.4f} ±{abs(R[0,i]-R[1,i])/2:.4f}' for i,a in enumerate(A)))
    m=R[:,1:].mean(0); f=F[1:]/100
    for nm,gg in [('linear',f),('sqrt',np.sqrt(f))]:
      k=(gg@m)/(gg@gg); print(f'   fit {nm}: k={k:+.4f} SSE={np.sum((m-k*gg)**2)*1e6:.2f}e-6')
    # cross-seed blind readout: calibrate sqrt curve on one seed (10..100), invert the other seed's points
    for cal,test in [(0,1),(1,0)]:
      kk=(np.sqrt(f)@R[cal,1:])/(np.sqrt(f)@np.sqrt(f))
      est=np.clip(R[test,1:]/kk,0,None)**2*100
      print(f'   blind readout (calib seed{cal} -> seed{test}, sqrt curve): true 10/25/50/100 -> est '+'/'.join(f'{e:.0f}' for e in est)+f'; noise point 0%b -> {max(R[test,0],0)/kk**1*0 if False else (max(R[test,0],0)/kk)**2*100:.1f}%')
