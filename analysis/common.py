import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import numpy as np,pickle
from scipy.stats import rankdata
import json as _json, re as _re, gzip as _gzip, base64 as _b64
def load(files):
  S={}
  for f in files:
    for c in _json.load(open(f))['cells']:
      for o in c.get('outputs',[]):
        t=o.get('text','');t=''.join(t) if isinstance(t,list) else (t or '')
        for m in _re.finditer(r'SCORES\|([^|]+)\|(\d+)\|([A-Za-z0-9+/=]+)',t):
          S[(m.group(1).split(':')[-1],int(m.group(2)))]=np.array(_json.loads(_gzip.decompress(_b64.b64decode(m.group(3)))),float)
  return S
# scores of dv5 (410M) and dv6 (1.4B) runs, parsed from the result notebooks
M={'410M':load([find_nb('dv5_continued_pretrain_results.ipynb')]),
   '1.4B':load([find_nb('dv6a_base_web21a_web21b_results.ipynb'),find_nb('dv6b_web25_synth_results.ipynb')])}
SRC=np.repeat(['open_qa','wiki_csai','reddit_eli5'],300)
def auc(neg,pos):
  s=np.r_[neg,pos]; r=rankdata(s); n1=len(pos); n0=len(neg)
  return (r[n0:].sum()-n1*(n1+1)/2)/(n1*n0)
def arms(name):
  S=M[name]; last=max(s for (a,s) in S if a=='web25'); half=sorted({s for (a,s) in S if a=='web25'})[1]
  H={a:S[(a,0 if a=='base' else last)][:1800].reshape(900,2) for a in ['base','web21a','web21b','web25','synth']}
  return H,last,S
