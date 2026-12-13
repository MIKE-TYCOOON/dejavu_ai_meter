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
S=load('dv8_ai_meter_seed0_results.ipynb'); S7=load('dv7_dose_response_results.ipynb')
def gap(x,ds): y=(x[:1800] if ds=='HC3' else x[3390:5190]).reshape(900,2); return y[:,0]-y[:,1]
CAL=[('cal010',1),('cal030',3),('cal100',10),('cal300',30)]
SIG=0.003  # run-to-run noise (sd) from dv7: other-2021-dump points & seed differences
rng=np.random.default_rng(7); B=[rng.integers(0,900,900) for _ in range(1000)]
def per_q(arm,ds,src=S): return gap(src[(arm,610)],ds)-gap(S[('cal000',610)],ds)
def invert(d,cf,cd):
  # cf fractions incl 0, cd deltas incl 0 (monotone assumed); piecewise linear in sqrt(f)
  x=np.sqrt(np.array(cf)); y=np.array(cd)
  if d<=y[0]: return 0.0
  if d>=y[-1]:
    k=(y[-1]-y[-2])/(x[-1]-x[-2]); return float((x[-1]+(d-y[-1])/k)**2)
  return float(np.interp(d,y,x)**2)
res={}
for ds in ['HC3','M4','both']:
  dss=['HC3','M4'] if ds=='both' else [ds]
  D=lambda arm,src=S: np.mean([per_q(arm,d,src) for d in dss],0)
  cf=[0]+[f for _,f in CAL]; cd=[0]+[D(a).mean() for a,_ in CAL]
  print(f'\n=== {ds}: calibration (Δgap vs cal000) ===')
  for (a,f),v in zip(CAL,cd[1:]): print(f'  {f:3d}% ChatGPT -> Δ {v:+.4f}')
  targets=[('blindA',5,S),('blindB',20,S),('y2022',None,S),('y2023',None,S),('y2024',None,S)]
  for name,true,src in targets:
    dq=D(name); d=dq.mean()
    # bootstrap over questions (recompute calibration too) + run noise
    est=[]
    for b in B[:400]:
      cdb=[0]+[D(a)[b].mean()+rng.normal(0,SIG) for a,_ in CAL]
      cdb=list(np.maximum.accumulate(cdb))
      est.append(invert(dq[b].mean()+rng.normal(0,SIG),cf,cdb))
    e=invert(d,cf,list(np.maximum.accumulate(cd)))
    lo,hi=np.percentile(est,[10,90])
    res[(ds,name)]=(d,e,lo,hi,true)
    print(f'  {name:7s} Δ {d:+.4f} -> est {e:5.1f}%  [80%: {lo:4.1f}, {hi:4.1f}]'+(f'   TRUE {true}%' if true else ''))
  # 2025 from dv7 (seed 0, same code): reference = dv7 mix000 (its own 0%) 
  d25=np.mean([gap(S7[('mix100',610)],d)-gap(S7[('mix000',610)],d) for d in dss],0).mean()
  print(f'  y2025(dv7, vs dv7 0%) Δ {d25:+.4f} -> est {invert(d25,cf,list(np.maximum.accumulate(cd))):.1f}%')
