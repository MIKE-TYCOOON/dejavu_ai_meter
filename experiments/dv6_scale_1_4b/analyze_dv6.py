import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import json,base64,gzip,numpy as np,csv
S={}
for f in [find_nb('dv6a_base_web21a_web21b_results.ipynb'),find_nb('dv6b_web25_synth_results.ipynb')]:
  nb=json.load(open(f))
  for c in nb['cells']:
    for o in c.get('outputs',[]):
      for l in ''.join(o.get('text','')).split('\n'):
        if l.startswith('SCORES|'):
          _,tag,step,b=l.split('|',3); S[(tag.split(':')[1],int(step))]=np.array(json.loads(gzip.decompress(base64.b64decode(b))),float)
rng=np.random.default_rng(0)
def ci(d):
  bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]; return f"{d.mean():+.4f} [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]"
H=lambda k:S[k][:1800].reshape(900,2)
ref={k:(H((k,610))) for k in ['web21a','web21b','web25','synth']}
m21=(ref['web21a']+ref['web21b'])/2
rows=[]
for arm in ['base','web21a','web21b','web25','synth']:
  x=H((arm,0 if arm=='base' else 610)); rows.append([arm,round(x[:,0].mean(),4),round(x[:,1].mean(),4),round((x[:,0]-x[:,1]).mean(),4)])
  print(rows[-1])
with open('dv6_summary.csv','w') as f: w=csv.writer(f); w.writerow(['arm','hc3_human_bpb','hc3_chatgpt_bpb','gap']); w.writerows(rows)
for arm in ['web25','synth']:
  x=ref[arm]; print(arm,'Δgap',ci((x[:,0]-x[:,1])-(m21[:,0]-m21[:,1])),'Δgpt',ci(x[:,1]-m21[:,1]),'Δhuman',ci(x[:,0]-m21[:,0]))
print('noise a-b',ci((ref['web21a'][:,0]-ref['web21a'][:,1])-(ref['web21b'][:,0]-ref['web21b'][:,1])))
# code
for arm in ['base','web21a','web21b','web25','synth']:
  x=S[(arm,0 if arm=='base' else 610)][1800:]; print(arm,'code len',len(x))
