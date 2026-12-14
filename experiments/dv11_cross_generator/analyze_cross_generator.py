# Analysis of the dv11 cross-generator test (PREREG_cross_generator.md).
# usage: python analyze_cross_generator.py dv11_cross_generator_results.ipynb
# Calibration = mean of 3 seeds of dv8 (seeds 0, 1, 2), same as analyze_three_seeds_binoculars.py.
import json,base64,gzip,re,sys,numpy as np
import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
def load(f):
  S={}
  for c in json.load(open(f))['cells']:
    for o in c.get('outputs',[]):
      t=o.get('text','');t=''.join(t) if isinstance(t,list) else (t or '')
      for m in re.finditer(r'SCORES\|([^|]+)\|(\d+)\|([A-Za-z0-9+/=]+)',t):
        S[(m.group(1),int(m.group(2)))]=np.array(json.loads(gzip.decompress(base64.b64decode(m.group(3)))),float)
  return S
X=load(sys.argv[1])
SS={0:load(find_nb('dv8_ai_meter_seed0_results.ipynb')),1:load(find_nb('dv8_ai_meter_seed1_results.ipynb')),2:load(find_nb('dv8_ai_meter_seed2_binoculars_results.ipynb'))}
print('arms in dv11:', sorted({a for a,s in X if s==610}))
def gap(x,ds): y=(x[:1800] if ds=='HC3' else x[3390:5190]).reshape(900,2); return y[:,0]-y[:,1]
def G(x): return np.mean([gap(x,d) for d in ['HC3','M4']],0)
def D(S,arm,ref='cal000',step=610): return G(S[(arm,step)])-G(S[(ref,step)])
CAL=[('cal010',1),('cal030',3),('cal100',10),('cal300',30)]
seeds=[0,1,2]
def invert(d,cf,cd):
  x=np.sqrt(np.array(cf)); y=np.maximum.accumulate(np.array(cd))
  if d<=y[0]: return 0.0
  if d>=y[-1]:
    k=(y[-1]-y[-2])/(x[-1]-x[-2]); return float((x[-1]+(d-y[-1])/k)**2)
  return float(np.interp(d,y,x)**2)
cf=[0]+[f for _,f in CAL]
cds={s:[0]+[D(SS[s],a).mean() for a,_ in CAL] for s in seeds}
cdm=list(np.mean([cds[s] for s in seeds],0))
print('calibration Δgap (mean of 3 seeds):',' '.join(f'{f}%:{c:+.4f}' for f,c in zip(cf[1:],cdm[1:])))
L0,L1,U1=5190,5490,5790
# ---- 1. manipulation check + reproducibility of the base ----
print('\n== 1. held-out BPB (manipulation check) and base reproducibility')
for s in [0,2]:
  for a in ['cal000','xl05','xl15']:
    k=(f'{a}_s{s}',610)
    if k in X:
      x=X[k]; print(f'  {a}_s{s}: llama {x[L0:L1].mean():.4f} | ultrachat {x[L1:U1].mean():.4f} | gap HC3 {gap(x,"HC3").mean():.4f} M4 {gap(x,"M4").mean():.4f}')
  if (f'cal000_s{s}',610) in X:
    print(f'  base s{s}: fresh gap {G(X[(f"cal000_s{s}",610)]).mean():.4f} vs old {G(SS[s][("cal000",610)]).mean():.4f} (diff {G(X[(f"cal000_s{s}",610)]).mean()-G(SS[s][("cal000",610)]).mean():+.4f})')
for a in ['xl05','xl15']:
  dl=[X[(f'{a}_s{s}',610)][L0:L1].mean()-X[(f'cal000_s{s}',610)][L0:L1].mean() for s in [0,2] if (f'{a}_s{s}',610) in X and (f'cal000_s{s}',610) in X]
  du=[X[(f'{a}_s{s}',610)][L1:U1].mean()-X[(f'cal000_s{s}',610)][L1:U1].mean() for s in [0,2] if (f'{a}_s{s}',610) in X and (f'cal000_s{s}',610) in X]
  if dl: print(f'  {a}: ΔBPB vs fresh base  llama {np.mean(dl):+.4f}  ultrachat {np.mean(du):+.4f}  (per seed llama {[round(float(v),4) for v in dl]})')
# ---- 2. meter estimates ----
def delta(s,a,ref):
  base=X[(f'cal000_s{s}',610)] if ref=='fresh' else SS[s][('cal000',610)]
  return G(X[(f'{a}_s{s}',610)])-G(base)
def estimate(a,ref,SIG,q,seed=11):
  ss=[s for s in [0,2] if (f'{a}_s{s}',610) in X and (ref=='old' or (f'cal000_s{s}',610) in X)]
  if not ss: return None
  dq=[delta(s,a,ref) for s in ss]; d=np.mean([x.mean() for x in dq]); e=invert(d,cf,cdm)
  r=np.random.default_rng(seed); est=[]
  for _ in range(800):
    b=r.integers(0,900,900)
    cdb=[0]+[np.mean([D(SS[s],c)[b].mean() for s in seeds])+r.normal(0,SIG/np.sqrt(3)) for c,_ in CAL]
    # fresh base: two runs per seed in the difference (arm + base) -> noise sqrt(2) bigger per seed than one run
    nr=np.sqrt(2) if ref=='fresh' else 1.0
    est.append(invert(np.mean([x[b].mean() for x in dq])+r.normal(0,nr*SIG/np.sqrt(len(ss))),cf,cdb))
  lo,hi=np.percentile(est,q); return ss,d,e,lo,hi,[invert(x.mean(),cf,cdm) for x in dq]
print('\n== 2. AI-meter on Llama-3-70B-Instruct text (true share by tokens)')
K={}
for ref in ['fresh','old']:
  print(f' base = {ref} cal000' + ('  [PRIMARY]' if ref=='fresh' else '  [secondary]'))
  for a,true in [('xl05',5),('xl15',15)]:
    r80=estimate(a,ref,0.003,(10,90)); 
    if r80 is None: print(f'  {a}: missing'); continue
    ss,d,e,lo,hi,per=r80; _,_,_,lo95,hi95,_=estimate(a,ref,0.0035,(2.5,97.5))
    K[(ref,a)]=(e,lo,hi,true)
    print(f'  {a} TRUE {true:2d}% seeds {ss} Δgap {d:+.4f} -> est {e:5.1f}% [80%: {lo:4.1f},{hi:4.1f}] [95%,σ.0035: {lo95:4.1f},{hi95:4.1f}] k={e/true:.2f} per-seed {[round(p,1) for p in per]}')
  for ds in ['HC3','M4']:
    out=[]
    for a in ['xl05','xl15']:
      ss=[s for s in [0,2] if (f'{a}_s{s}',610) in X and (ref=='old' or (f'cal000_s{s}',610) in X)]
      if not ss: continue
      base=lambda s: X[(f'cal000_s{s}',610)] if ref=='fresh' else SS[s][('cal000',610)]
      dd=np.mean([(gap(X[(f'{a}_s{s}',610)],ds)-gap(base(s),ds)).mean() for s in ss])
      cal=[np.mean([(gap(SS[s][(c,610)],ds)-gap(SS[s][('cal000',610)],ds)).mean() for s in seeds]) for c in ['cal030','cal100']]
      out.append(f'{a} Δ{ds} {dd:+.4f}')
    print(f'   by dataset: '+' | '.join(out)+f'  (ChatGPT calib {ds}: 3% {cal[0]:+.4f}, 10% {cal[1]:+.4f})')
# ---- 3. verdict by prereg + symmetric error factor ----
print('\n== 3. verdict (PREREG_cross_generator.md, primary = fresh base)')
ref='fresh' if ('fresh','xl15') in K else 'old'
if ('fresh','xl15') not in K: print('  WARNING: fresh base missing, verdict on old base')
if (ref,'xl05') in K and (ref,'xl15') in K:
  ks={a:K[(ref,a)][0]/K[(ref,a)][3] for a in ['xl05','xl15']}
  sym={a:max(k,1/k) for a,k in ks.items()}
  for a in ['xl05','xl15']:
    e,lo,hi,true=K[(ref,a)]
    print(f'  {a}: true {true}% -> est {e:.1f}% [80%: {lo:.1f},{hi:.1f}] | k = est/true = {ks[a]:.2f} | symmetric error factor max(k,1/k) = {sym[a]:.2f}')
  print(f'  symmetric error factor over both mixes: arithmetic mean {np.mean(list(sym.values())):.2f}, geometric mean {np.exp(np.mean(np.log(list(sym.values())))):.2f}')
  k=np.mean(list(ks.values()))
  inside=all(K[(ref,a)][1]<=K[(ref,a)][3]<=K[(ref,a)][2] for a in ['xl05','xl15'])
  e15,lo15,hi15,_=K[(ref,'xl15')]
  if inside and 0.7<=k<=1.3: v='TRANSFERS'
  elif k<0.7 and hi15<15: v='UNDERESTIMATES (meter measures "gpt-3.5 equivalent")'
  elif k>1.3 and lo15>15: v='OVERESTIMATES'
  else: v='INCONCLUSIVE'
  print(f'  pre-registered rule: both true shares inside 80%: {inside} | mean of raw ratios k = {k:.2f}')
  print(f'  verdict: {v}')
  print('  note: the mean of raw ratios lets over- and under-estimation cancel; report the two mixes separately and the symmetric factor instead.')
