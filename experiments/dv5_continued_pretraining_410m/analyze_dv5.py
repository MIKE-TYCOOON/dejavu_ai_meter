import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
def load_code_meta():
    """Code-snippet metadata embedded in dv4_recheck_and_hc3_did.ipynb (cell 2)."""
    import json as _j, gzip as _g, base64 as _b, re as _r
    s=''.join(_j.load(open(find_nb('dv4_recheck_and_hc3_did.ipynb')))['cells'][2]['source'])
    return _j.loads(_g.decompress(_b.b64decode(_r.search(r"code_data=json.loads\(gzip.decompress\(base64.b64decode\('([^']+)'",s).group(1))))
import json,sys,re,gzip,base64
import numpy as np,pandas as pd
nb=json.load(open(sys.argv[1]))
S={}
for c in nb['cells']:
    for o in c.get('outputs',[]):
        t=o.get('text','');t=''.join(t) if isinstance(t,list) else (t or '')
        for m in re.finditer(r'SCORES\|([^|]+)\|(\d+)\|([A-Za-z0-9+/=]+)',t):
            S[(m.group(1),int(m.group(2)))]=np.array(json.loads(gzip.decompress(base64.b64decode(m.group(3)))),float)
print('have',sorted(S))
hm=pd.DataFrame([{'pid':f'{fn}:{i}','src':fn.split('.')[0],'group':g} for fn in ['open_qa.jsonl','wiki_csai.jsonl','reddit_eli5.jsonl'] for i in range(300) for g in ['human','chatgpt']])
code=load_code_meta()
cm=pd.DataFrame([{k:d[k] for k in ['group','repo']} for d in code])
common=sorted(set(cm[cm.group=='ai'].repo)&set(cm[cm.group=='human'].repo))
NH=len(hm)
def hc_pair(b):
    x=hm.copy(); x['bpb']=b[:NH]; w=x.pivot(index='pid',columns='group',values='bpb'); return (w['human']-w['chatgpt'])
def code_repo(b):
    x=cm.copy(); x['bpb']=b[NH:]; g=x[x.repo.isin(common)].groupby(['repo','group']).bpb.mean().unstack(); return g['human']-g['ai']
base=S[('base',0)]; hb=hc_pair(base); cb=code_repo(base)
rows=[]
for (arm,step),b in sorted(S.items(),key=lambda k:(k[0][0]!='base',k[0][0],k[0][1])):
    h=hc_pair(b); c=code_repo(b)
    x=hm.copy(); x['bpb']=b[:NH]
    rows.append(dict(arm=arm,step=step,hc_h=x[x.group=='human'].bpb.mean(),hc_gpt=x[x.group=='chatgpt'].bpb.mean(),hc_gap=h.mean(),d_hc_gap=(h-hb).mean(),
                     rel_gap=(h/((x.groupby('pid').bpb.mean()))).mean(),code_h=b[NH:][cm.group=='human'].mean(),code_ai=b[NH:][cm.group=='ai'].mean(),
                     code_old=b[NH:][cm.group=='old'].mean(),code_gap=c.mean(),d_code_gap=(c-cb).mean()))
R=pd.DataFrame(rows); pd.set_option('display.width',250); print(R.round(4).to_string(index=False))
rng=np.random.default_rng(0)
def boot_diff(a1,a2,step,kind='hc',B=2000):
    f=hc_pair if kind=='hc' else code_repo
    d=(f(S[(a1,step)])-f(S[(a2,step)])).values
    bs=[rng.choice(d,len(d)).mean() for _ in range(B)]
    return d.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5)
arms=sorted({a for a,_ in S if a!='base'}); steps=sorted({s for a,s in S if a!='base'})
print('\nPaired differences in gap (bootstrap over HC3 questions / code repos):')
for step in steps:
    for a1,a2 in [('web21b','web21a'),('web25','web21a'),('web25','web21b'),('synth','web21a'),('synth','web21b')]:
        if (a1,step) in S and (a2,step) in S:
            for k in ['hc','code']:
                m,lo,hi=boot_diff(a1,a2,step,k); print(f'step {step:5d} {k:4s} {a1}-{a2}: {m:+.4f} [{lo:+.4f},{hi:+.4f}]')
R.to_csv(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'dv5_summary.csv'),index=False)
