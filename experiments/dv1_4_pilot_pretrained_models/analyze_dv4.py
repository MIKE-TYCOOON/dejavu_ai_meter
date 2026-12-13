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
import json,sys,re,gzip,base64,collections
import numpy as np,pandas as pd,scipy.stats as st
nb=json.load(open(sys.argv[1]))
S={'A':{},'B':{}}; meta=None; fails=[]
for c in nb['cells']:
    for o in c.get('outputs',[]):
        t=o.get('text','');t=''.join(t) if isinstance(t,list) else (t or '')
        for m in re.finditer(r'SCORES\|([AB])\|([^|]+)\|([^|]+)\|([A-Za-z0-9+/=]+)',t):
            S[m.group(1)][m.group(2)]={'date':m.group(3),'bpb':json.loads(gzip.decompress(base64.b64decode(m.group(4))))}
        m=re.search(r'HC3 meta\|([A-Za-z0-9+/=]+)',t)
        if m: meta=json.loads(gzip.decompress(base64.b64decode(m.group(1))))
        fails+=[l for l in t.split('\n') if l.startswith('FAIL')]
print('A models',len(S['A']),'B models',len(S['B']),'fails',fails)
json.dump({'S':S,'hc_meta':meta},open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'dv4_scores.json'),'w'))
rng=np.random.default_rng(0)
# ---------- Part A ----------
code=load_code_meta()
cm=pd.DataFrame([{k:d[k] for k in ['group','repo','lang']} for d in code])
common=sorted(set(cm[cm.group=='ai'].repo)&set(cm[cm.group=='human'].repo))
pilot=json.load(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'pilot_scores.json')))
rows=[]
for mid,v in S['A'].items():
    x=cm.copy(); x['bpb']=v['bpb']
    g=x[x.repo.isin(common)].groupby(['repo','group']).bpb.mean().unstack(); diff=(g['human']-g['ai']).values
    bs=[rng.choice(diff,len(diff)).mean() for _ in range(2000)]
    r=dict(model=mid.split('/')[1],date=v['date'],bpb_h=x[x.group=='human'].bpb.mean(),bpb_ai=x[x.group=='ai'].bpb.mean(),bpb_old=x[x.group=='old'].bpb.mean(),
           gap=diff.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),med_gap=x[x.group=='human'].bpb.median()-x[x.group=='ai'].bpb.median())
    if mid in pilot:
        p=np.array(pilot[mid]['bpb'],float); q=np.array(v['bpb'],float); ok=np.isfinite(p)&np.isfinite(q)
        xp=cm.copy(); xp['bpb']=p; gp=xp[xp.repo.isin(common)].groupby(['repo','group']).bpb.mean().unstack()
        r.update(pilot_gap=(gp['human']-gp['ai']).mean(),pilot_bpb_h=xp[xp.group=='human'].bpb.mean(),corr_vs_pilot=np.corrcoef(p[ok],q[ok])[0,1])
    rows.append(r)
A=pd.DataFrame(rows).sort_values('date'); pd.set_option('display.width',250)
print('\n=== PART A (fp32, bs=1) ==='); print(A.round(4).to_string(index=False))
if len(A)>=4: print('gap~date spearman',st.spearmanr(pd.to_datetime(A.date).map(lambda d:d.toordinal()),A.gap))
# ---------- Part B ----------
if meta and S['B']:
    hm=pd.DataFrame(meta); rows=[]; per={}
    for mid,v in S['B'].items():
        x=hm.copy(); x['bpb']=v['bpb']; w=x.pivot_table(index=['pid','src'],columns='group',values='bpb').dropna()
        w['d']=w['human']-w['chatgpt']; w['rd']=w['d']/((w['human']+w['chatgpt'])/2); per[mid]=w
        r=dict(model=mid.split('/')[1],date=v['date'],post=int(v['date']>='2024'),mean_bpb=x.bpb.mean(),gap=w.d.mean(),rel_gap=w.rd.mean())
        for s_,ws in w.groupby(level='src'): r['gap_'+s_.split('.')[0]]=ws.d.mean()
        rows.append(r)
    B=pd.DataFrame(rows).sort_values('date'); print('\n=== PART B (HC3 paired, human-chatgpt; >0 = ChatGPT easier) ==='); print(B.round(4).to_string(index=False))
    pre=[m for m in per if S['B'][m]['date']<'2024']; post=[m for m in per if S['B'][m]['date']>='2024']
    pids=per[pre[0]].index
    D=lambda col,ix:np.mean([per[m].loc[ix,col].mean() for m in post])-np.mean([per[m].loc[ix,col].mean() for m in pre])
    for col in ['d','rd']:
        est=D(col,pids); bs=[]
        for _ in range(1000):
            ix=pids[rng.integers(0,len(pids),len(pids))]; bs.append(D(col,ix))
        print(f'DiD POST-PRE ({col}): {est:+.4f}  95% CI [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]  p~{2*min(np.mean(np.array(bs)<=0),np.mean(np.array(bs)>=0)):.3f}')
    import statsmodels.formula.api as smf
    for y in ['gap','rel_gap']:
        f=smf.ols(f'{y} ~ post + np.log(mean_bpb)',B).fit(); print(y,'~ post + log(capability): post',round(f.params['post'],4),'se',round(f.bse['post'],4),'p',round(f.pvalues['post'],3))
    print('gap~date spearman',st.spearmanr(pd.to_datetime(B.date).map(lambda d:d.toordinal()),B.gap))
    print('gap~mean_bpb spearman',st.spearmanr(B.mean_bpb,B.gap))
    A.to_csv(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'dv4_part_a_code.csv'),index=False); B.to_csv(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'dv4_part_b_hc3.csv'),index=False)
