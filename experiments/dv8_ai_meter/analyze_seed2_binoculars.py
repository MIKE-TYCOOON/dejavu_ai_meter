# Analysis of the seed-2 run: AI-meter with 3 seeds (dv8 s0, dv8s1 s1, dv8s2 s2) + Binoculars vs meter.
# usage: python3 analyze_seed2_binoculars.py <seed2_results.ipynb>
import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import json,base64,gzip,re,sys,numpy as np
def load(f):
  S={}
  for c in json.load(open(f))['cells']:
    for o in c.get('outputs',[]):
      t=o.get('text','');t=''.join(t) if isinstance(t,list) else (t or '')
      for m in re.finditer(r'SCORES\|([^|]+)\|(\d+)\|([A-Za-z0-9+/=]+)',t):
        S[(m.group(1),int(m.group(2)))]=np.array(json.loads(gzip.decompress(base64.b64decode(m.group(3)))),float)
  return S
D2=load(sys.argv[1])
SS={0:load(find_nb('dv8_ai_meter_results.ipynb')),1:load(find_nb('dv8s1_ai_meter_seed1_results.ipynb')),2:D2}
S7={0:load(find_nb('dv7_dose_response_results.ipynb')),1:load(find_nb('dv7s1_dose_response_seed1_results.ipynb'))}
print('arms in seed-2 run:', sorted({a for a,_ in D2 if not a.startswith('bino_')}))
def gap(x,ds): y=(x[:1800] if ds=='HC3' else x[3390:5190]).reshape(900,2); return y[:,0]-y[:,1]
def D(S,arm,ref='cal000',step=610): return np.mean([gap(S[(arm,step)],d)-gap(S[(ref,step)],d) for d in ['HC3','M4']],0)
CAL=[('cal010',1),('cal030',3),('cal100',10),('cal300',30)]
seeds=[s for s in SS if all((a,610) in SS[s] for a,_ in CAL+[('cal000',0)])]
print('seeds with full calibration:', seeds)
def invert(d,cf,cd):
  x=np.sqrt(np.array(cf)); y=np.maximum.accumulate(np.array(cd))
  if d<=y[0]: return 0.0
  if d>=y[-1]:
    k=(y[-1]-y[-2])/(x[-1]-x[-2]); return float((x[-1]+(d-y[-1])/k)**2)
  return float(np.interp(d,y,x)**2)
cf=[0]+[f for _,f in CAL]
cds={s:[0]+[D(SS[s],a).mean() for a,_ in CAL] for s in seeds}
cdm=list(np.mean([cds[s] for s in seeds],0))
print('== calibration Δgap (HC3+M4)')
for i,(a,f) in enumerate(CAL): print(f'  {f:3d}% '+' '.join(f's{s} {cds[s][i+1]:+.4f}' for s in seeds)+f'  mean {cdm[i+1]:+.4f}')
rng=np.random.default_rng(11); SIG=0.003
def DD(s,name):
  if name=='y2025' and s in S7: return np.mean([gap(S7[s][('mix100',610)],d)-gap(S7[s][('mix000',610)],d) for d in ['HC3','M4']],0)
  return D(SS[s],name)
def has(s,name): return (name=='y2025' and s in S7) or (name,610) in SS[s]
def estimate(name):
  ss=[s for s in SS if has(s,name)]; dq=[DD(s,name) for s in ss]
  d=np.mean([x.mean() for x in dq]); e=invert(d,cf,cdm); est=[]
  for _ in range(600):
    b=rng.integers(0,900,900)
    cdb=[0]+[np.mean([D(SS[s],a)[b].mean() for s in seeds])+rng.normal(0,SIG/np.sqrt(len(seeds))) for a,_ in CAL]
    est.append(invert(np.mean([x[b].mean() for x in dq])+rng.normal(0,SIG/np.sqrt(len(ss))),cf,cdb))
  lo,hi=np.percentile(est,[10,90]); return ss,d,e,lo,hi,[invert(x.mean(),cf,cdm) for x in dq]
print('\n== blind test')
for name,true in [('blindC',2),('blindA',5),('blindD',15),('blindB',20)]:
  ss,d,e,lo,hi,per=estimate(name); print(f'  {name} TRUE {true:2d}% seeds {ss} Δ {d:+.4f} -> est {e:5.1f}% [80%: {lo:4.1f},{hi:4.1f}] per-seed {[round(p,1) for p in per]}')
print('\n== web by year (meter)')
METER={}
for name in ['y2022','y2023','y2024','y2025']:
  ss,d,e,lo,hi,per=estimate(name); METER[name]=(e,lo,hi)
  print(f'  {name} seeds {ss} Δ {d:+.4f} -> est {e:5.1f}% [80%: {lo:4.1f},{hi:4.1f}] per-seed {[round(p,1) for p in per]}')
# ---- Binoculars ----
B={a[5:]:v for (a,n),v in D2.items() if a.startswith('bino_')}
if not B: print('\nno Binoculars output'); sys.exit()
T_LOW,T_ACC=0.8536432310785527,0.9015310749276843
sc={k:v[:,0] for k,v in B.items()}
print('\n== Binoculars: flagged share (score < threshold)')
for k in ['hc3','m4','gpt','web21','web22','web23','web24','web25']:
  if k not in sc: continue
  x=sc[k]; extra=''
  if k in ('hc3','m4'):
    h,g=x.reshape(-1,2)[:,0],x.reshape(-1,2)[:,1]
    extra=f' | human {np.mean(h<T_LOW)*100:.1f}%/{np.mean(h<T_ACC)*100:.1f}%  chatgpt {np.mean(g<T_LOW)*100:.1f}%/{np.mean(g<T_ACC)*100:.1f}%'
  print(f'  {k:6s} n={len(x):4d} low-fpr {np.mean(x<T_LOW)*100:5.1f}% | acc {np.mean(x<T_ACC)*100:5.1f}%{extra}')
# own threshold: 1% FPR on pre-ChatGPT web21; adjusted classify-and-count share by docs
T1=np.quantile(sc['web21'],0.01)
def adj(x,t):
  fpr=np.mean(sc['web21']<t); tpr=np.mean(sc['gpt']<t); return (np.mean(x<t)-fpr)/(tpr-fpr)*100
print(f'\n== Binoculars estimate of AI share (docs), adjusted: (flag-FPR_web21)/(TPR_gpt-FPR_web21); own T at 1% FPR = {T1:.4f}')
rb=np.random.default_rng(5)
for k in ['web22','web23','web24','web25']:
  row=[]
  for t,lab in [(T_LOW,'low-fpr'),(T_ACC,'acc'),(T1,'own1%')]:
    bs=[]
    for _ in range(400):
      w=sc['web21'][rb.integers(0,len(sc['web21']),len(sc['web21']))]; g=sc['gpt'][rb.integers(0,len(sc['gpt']),len(sc['gpt']))]; x=sc[k][rb.integers(0,len(sc[k]),len(sc[k]))]
      bs.append((np.mean(x<t)-np.mean(w<t))/(np.mean(g<t)-np.mean(w<t))*100)
    lo,hi=np.percentile(bs,[10,90]); row.append(f'{lab} {adj(sc[k],t):5.1f}% [{lo:.1f},{hi:.1f}]')
  m=METER.get('y20'+k[3:])
  print(f'  {k}: '+' | '.join(row)+(f' || meter {m[0]:.1f}% [{m[1]:.1f},{m[2]:.1f}]' if m else ''))
