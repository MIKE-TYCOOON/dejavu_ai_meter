import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import json,base64,gzip,re,numpy as np
from scipy.stats import rankdata
def roc_auc_score(y,s):
  r=rankdata(s); n1=y.sum(); n0=len(y)-n1; return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def load(files):
  S={}
  for f in files:
    nb=json.load(open(f))
    for c in nb['cells']:
      for o in c.get('outputs',[]):
        t=o.get('text','');t=''.join(t) if isinstance(t,list) else (t or '')
        for m in re.finditer(r'SCORES\|([^|]+)\|(\d+)\|([A-Za-z0-9+/=]+)',t):
          S[(m.group(1).split(':')[-1],int(m.group(2)))]=np.array(json.loads(gzip.decompress(base64.b64decode(m.group(3)))),float)
  return S
M={'410M':load([find_nb('dv5_continued_pretrain_results.ipynb')]),
   '1.4B':load([find_nb('dv6a_base_web21a_web21b_results.ipynb'),find_nb('dv6b_web25_synth_results.ipynb')])}
src=np.repeat(['open_qa','wiki_csai','reddit_eli5'],300)
rng=np.random.default_rng(0)
for name,S in M.items():
  last=max(s for (a,s) in S if a=='web25')
  arms=['base','web21a','web21b','web25','synth']
  H={a:S[(a,0 if a=='base' else last)][:1800].reshape(900,2) for a in arms}
  print(f'\n===== {name} (step {last}) =====')
  # (1) detector: score = -BPB, positive = ChatGPT. Threshold from web21 (pooled a+b): FPR 5% on human
  ref=np.concatenate([H['web21a'][:,0],H['web21b'][:,0]])
  thr=np.percentile(ref,5)  # human BPB below thr -> flagged as ChatGPT
  thr_gpt=np.median(np.concatenate([H['web21a'][:,1],H['web21b'][:,1]]))
  print('DETECTOR thr(BPB)=%.4f calibrated on web21 humans FPR=5%%'%thr)
  for a in arms:
    h,g=H[a][:,0],H[a][:,1]
    y=np.r_[np.zeros(900),np.ones(900)]; s=-np.r_[h,g]
    auc=roc_auc_score(y,s)
    # harder: reddit only
    r=src=='reddit_eli5'; auc_r=roc_auc_score(np.r_[np.zeros(r.sum()),np.ones(r.sum())],-np.r_[h[r],g[r]])
    print(f'  {a:7s} AUROC {auc:.4f} (reddit {auc_r:.4f}) | FPR(human flagged) {np.mean(h<thr)*100:5.1f}% | TPR {np.mean(g<thr)*100:5.1f}%')
  # (3) preference proxy: pairwise, model "prefers" the answer with lower BPB
  print('PREFERENCE proxy: share of questions where human answer has lower BPB than ChatGPT')
  for a in arms:
    h,g=H[a][:,0],H[a][:,1]
    p=np.mean(h<g); bs=[np.mean((h<g)[i]) for i in [rng.integers(0,900,900) for _ in range(1000)]]
    # length/difficulty-normalized: ratio
    lr=np.log(h/g)
    print(f'  {a:7s} P(human preferred) {p*100:4.1f}% [{np.percentile(bs,2.5)*100:.1f},{np.percentile(bs,97.5)*100:.1f}] | mean log(BPB_h/BPB_gpt) {lr.mean():.3f}')
  # (2) audit: gap shift vs mean web21
  m=(H['web21a']+H['web21b'])/2; gm=m[:,0]-m[:,1]
  print('AUDIT Δgap vs web21 mean:')
  for a in arms:
    d=(H[a][:,0]-H[a][:,1])-gm; bs=[d[rng.integers(0,900,900)].mean() for _ in range(1000)]
    print(f'  {a:7s} {d.mean():+.4f} [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]  Δgpt {(H[a][:,1]-m[:,1]).mean():+.4f} Δhuman {(H[a][:,0]-m[:,0]).mean():+.4f}')
