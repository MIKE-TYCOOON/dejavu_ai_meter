# AI-meter: 2 seeds (dv8 seed 0 + dv8 seed 1). Δgap vs own cal000, HC3+M4 average.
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
SS={0:load('dv8_ai_meter_seed0_results.ipynb'),1:load('dv8_ai_meter_seed1_results.ipynb')}
S7=load('dv7_dose_response_results.ipynb')
def gap(x,ds): y=(x[:1800] if ds=='HC3' else x[3390:5190]).reshape(900,2); return y[:,0]-y[:,1]
def D(S,arm,step=610): return np.mean([gap(S[(arm,step)],d)-gap(S[('cal000',step)],d) for d in ['HC3','M4']],0)
CAL=[('cal010',1),('cal030',3),('cal100',10),('cal300',30)]
def invert(d,cf,cd):
  x=np.sqrt(np.array(cf)); y=np.maximum.accumulate(np.array(cd))
  if d<=y[0]: return 0.0
  if d>=y[-1]:
    k=(y[-1]-y[-2])/(x[-1]-x[-2]); return float((x[-1]+(d-y[-1])/k)**2)
  return float(np.interp(d,y,x)**2)
cf=[0]+[f for _,f in CAL]
print('== calibration Δgap (HC3+M4), per seed and mean')
cds={s:[0]+[D(SS[s],a).mean() for a,_ in CAL] for s in SS}
for i,(a,f) in enumerate(CAL): print(f'  {f:3d}%  s0 {cds[0][i+1]:+.4f}  s1 {cds[1][i+1]:+.4f}  mean {(cds[0][i+1]+cds[1][i+1])/2:+.4f}')
cdm=[(a+b)/2 for a,b in zip(cds[0],cds[1])]
rng=np.random.default_rng(11); SIG=0.003
def estimate(name, seeds):
  dq=[D(SS[s],name) for s in seeds]
  d=np.mean([x.mean() for x in dq]); e=invert(d,cf,cdm)
  est=[]
  for _ in range(600):
    b=rng.integers(0,900,900)
    cdb=[0]+[np.mean([D(SS[s],a)[b].mean() for s in SS])+rng.normal(0,SIG/np.sqrt(2)) for a,_ in CAL]
    db=np.mean([x[b].mean() for x in dq])+rng.normal(0,SIG/np.sqrt(len(seeds)))
    est.append(invert(db,cf,cdb))
  lo,hi=np.percentile(est,[10,90]); per=[invert(x.mean(),cf,cdm) for x in dq]
  return d,e,lo,hi,per
print('\n== blind test (calibration = mean of 2 seeds)')
for name,true,seeds in [('blindC',2,[1]),('blindA',5,[0,1]),('blindD',15,[1]),('blindB',20,[0,1])]:
  d,e,lo,hi,per=estimate(name,seeds)
  print(f'  {name} TRUE {true:2d}%  Δ {d:+.4f} -> est {e:5.1f}% [80%: {lo:4.1f},{hi:4.1f}]  per-seed {[round(p,1) for p in per]}')
print('\n== web by year (both seeds)')
for name in ['y2022','y2023','y2024']:
  d,e,lo,hi,per=estimate(name,[0,1])
  print(f'  {name}  Δ {d:+.4f} -> est {e:5.1f}% [80%: {lo:4.1f},{hi:4.1f}]  per-seed {[round(p,1) for p in per]}')
d25=np.mean([gap(S7[('mix100',610)],d)-gap(S7[('mix000',610)],d) for d in ['HC3','M4']],0).mean()
print(f'  y2025 (dv7 seed0 vs own 0%)  Δ {d25:+.4f} -> est {invert(d25,cf,cdm):.1f}%')
print('\n== noise check: blindA s0 vs s1 Δ', round(D(SS[0],'blindA').mean(),4), round(D(SS[1],'blindA').mean(),4), '| blindB', round(D(SS[0],'blindB').mean(),4), round(D(SS[1],'blindB').mean(),4))
