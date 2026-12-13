# ==== CODE déjà vu, clean test (queued after the RESUME) ====
# Pythia-410M is continued-pretrained on 2021 code (codeparrot/github-code-clean) with 0/10/30% agent code added
# (added lines from agent PRs, AIDev v5, WITHOUT the 109 pilot repos). Eval: 742 pilot snippets (A agent / H human 2025-26 / O pre-2022).
# Criterion fixed before measuring (PREREG_agent_code.md): main metric = shape-adjusted Δgap(H−A) ag30 vs mean of c0,c0b, bootstrap over repos.
import time, datetime, re, json, math, gzip, base64, random, gc, collections
import numpy as np, torch, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer, AutoModelForCausalLM
DEADLINE=datetime.datetime(2026,12,11,9,25,tzinfo=datetime.timezone.utc).timestamp()  # 10:25 Zurich time
for _n in ['DOCS','DATA_ARM','model','opt','data','m']:
    if _n in globals(): del globals()[_n]
gc.collect(); torch.cuda.empty_cache()
assert 'ROWS' in globals() and len(ROWS)==742, 'pilot ROWS missing'
T0=time.time(); print('CODEDV START', datetime.datetime.utcnow().isoformat(), flush=True)
fs=HfFileSystem(token=False)
BASE='EleutherAI/pythia-410m-deduped'; ctok=AutoTokenizer.from_pretrained(BASE); CEOS=ctok.eos_token_id
CTOK=20_000_000; SEQ=1024; MB=8; ACC=4; LR=1e-4; WARM=100; CSEED=0
LANGS={'python','javascript','typescript','go','rust','java','c','c++','c#','ruby','php','shell','scala','lua','powershell','julia','kotlin','swift','dart'}
EXT=re.compile(r'\.(py|ts|tsx|js|jsx|mjs|go|rs|java|kt|swift|c|cc|cpp|h|hpp|cs|rb|php|dart|lua|sh|scala|vue|svelte|jl|ps1)$', re.I)
def tok_docs(texts, out):
    n=0
    for ids in ctok(texts, add_special_tokens=False)['input_ids']:
        out.append(np.array(ids+[CEOS],dtype=np.uint16)); n+=len(ids)+1
    return n
def load_code21(files, need):
    out=[]; n=0
    for f in files:
        try: pf=pq.ParquetFile(fs.open(f'datasets/codeparrot/github-code-clean/data/{f}','rb'))
        except Exception as e: print('skip',f,repr(e)[:150]); continue
        for b in pf.iter_batches(batch_size=2000, columns=['code','language']):
            texts=[c[:20000] for c,l in zip(b.column('code').to_pylist(), b.column('language').to_pylist()) if c and l and l.lower() in LANGS and len(c)>200]
            n+=tok_docs(texts,out)
            if n>=need: return out, n
    raise RuntimeError(f'code21: not enough tokens {n}')
EVAL_REPOS={r['repo'].lower() for r in ROWS}
def hunks(patch):
    res=[]; cur=[]
    for line in patch.split('\n'):
        if line.startswith('+') and not line.startswith('+++'): cur.append(line[1:])
        else:
            if cur: res.append('\n'.join(cur)); cur=[]
    if cur: res.append('\n'.join(cur))
    return [h[:6000] for h in res if len(h)>=200 and len(set(h))>15]
def load_agent(need):
    pr=pq.read_table(fs.open('datasets/hao-li/AIDev/pull_request.parquet','rb'), columns=['id','repo_url','agent']).to_pandas()
    pr['key']=pr['repo_url'].str.rstrip('/').str.split('/').str[-2:].str.join('/').str.lower()
    bad=set(pr.loc[pr['key'].isin(EVAL_REPOS),'id']); agent_of=dict(zip(pr['id'],pr['agent']))
    print('AIDev PRs', len(pr), '| excluded PRs from pilot repos', len(bad), flush=True)
    pf=pq.ParquetFile(fs.open('datasets/hao-li/AIDev/pr_commit_details.parquet','rb'))
    R=pf.metadata.num_row_groups; order=list(dict.fromkeys(list(range(0,R,max(1,R//40)))+list(range(1,R,max(1,R//40)))))
    out=[]; n=0; cnt=collections.Counter(); cap=need//8+1
    print('pr_commit_details row groups', R, flush=True)
    for rg in order:
        nrg=0
        for b in pf.iter_batches(row_groups=[rg], batch_size=20000, columns=['pr_id','filename','patch']):
            texts=[]
            for pid,fn,p in zip(b.column('pr_id').to_pylist(),b.column('filename').to_pylist(),b.column('patch').to_pylist()):
                if p is None or pid in bad or not fn or not EXT.search(fn): continue
                hs=hunks(p); texts+=hs; cnt[agent_of.get(pid,'?')]+=len(hs)
            k=tok_docs(texts,out); n+=k; nrg+=k
            if nrg>=cap or n>=need: break
        print(f'  agent rg {rg}/{R}: {n/1e6:.1f}M tok', flush=True)
        if n>=need: break
    print('agent hunks by agent', dict(cnt.most_common()), flush=True)
    if n<need: raise RuntimeError(f'agent: not enough tokens {n}')
    return out, n
t=time.time(); CD={}
CD['agent'],n=load_agent(int(0.3*CTOK)+SEQ+300_000); print(f'agent: {len(CD["agent"])} docs {n/1e6:.1f}M tok {time.time()-t:.0f}s', flush=True)
t=time.time(); CD['c21a'],n=load_code21([f'train-{i:05d}-of-00880.parquet' for i in range(100,110)], CTOK+SEQ+300_000); print(f'c21a: {len(CD["c21a"])} docs {time.time()-t:.0f}s', flush=True)
t=time.time(); CD['c21b'],n=load_code21([f'train-{i:05d}-of-00880.parquet' for i in range(500,510)], CTOK+SEQ+300_000); print(f'c21b: {len(CD["c21b"])} docs {time.time()-t:.0f}s', flush=True)
def ctake(docs, ntok):
    out=[]; n=0
    for d in docs:
        if n>=ntok: break
        out.append(d); n+=len(d)
    return out
def cmix(spec):
    need=CTOK+SEQ; d=[]
    for s,fr in spec.items():
        part=ctake(CD[s], int(need*fr)+1); d+=part
        print(f'  {s}: {sum(len(x) for x in part)/need*100:.2f}% of tokens', flush=True)
    random.Random(1).shuffle(d); a=np.concatenate(d); assert len(a)>=need, len(a); return a[:need]
CEVAL=[r['text'] for r in ROWS]; G=np.array([r['group'] for r in ROWS]); RP=np.array([r['repo'] for r in ROWS])
@torch.no_grad()
def ceval(model):
    model.eval(); out=[]
    for t in CEVAL:
        ids=torch.tensor([[CEOS]+ctok(t, add_special_tokens=False)['input_ids'][:2047]]).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg=model(input_ids=ids).logits[0,:-1].float()
        nll=torch.nn.functional.cross_entropy(lg, ids[0,1:], reduction='sum').item()
        out.append(round(nll/math.log(2)/len(t.encode('utf-8')),5))
    model.train(); return out
def cemit(arm, step, b):
    print(f'SCORES|code_{arm}|{step}|'+base64.b64encode(gzip.compress(json.dumps(b).encode())).decode())
    x=np.array(b); gaps=[x[(RP==r)&(G=='H')].mean()-x[(RP==r)&(G=='A')].mean() for r in sorted(set(RP))]
    print(f'code_{arm} step {step}: raw gap(H-A) {np.mean(gaps):+.4f} | bpb A {x[G=="A"].mean():.4f} H {x[G=="H"].mean():.4f} O {x[G=="O"].mean():.4f}', flush=True)
m0=AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda(); cemit('base',0,ceval(m0)); del m0; torch.cuda.empty_cache()
CARMS=[('c0',{'c21a':1.0}),('ag30',{'agent':0.30,'c21a':0.70}),('c0b',{'c21b':1.0}),('ag10',{'agent':0.10,'c21a':0.90})]
torch.backends.cuda.matmul.allow_tf32=True
CSTEPS=CTOK//(SEQ*MB*ACC); CCK={CSTEPS//2, CSTEPS}
for arm,spec in CARMS:
    if time.time()+36*60>DEADLINE: print('SKIP (deadline)', arm, flush=True); continue
    DATA_ARM=cmix(spec); print(f'code_{arm}: {spec}', flush=True)
    torch.manual_seed(CSEED)
    model=AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda(); model.train()
    opt=torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9,0.95), weight_decay=0.1)
    sched=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1,(s+1)/WARM)*(0.1+0.9*0.5*(1+math.cos(math.pi*min(s,CSTEPS)/CSTEPS))))
    data=torch.from_numpy(DATA_ARM.astype(np.int64)); nseq=(len(data)-1)//SEQ
    perm=torch.randperm(nseq, generator=torch.Generator().manual_seed(CSEED)); p=0; t=time.time()
    for step in range(1,CSTEPS+1):
        for _ in range(ACC):
            idx=perm[p:p+MB].tolist(); p+=MB
            x=torch.stack([data[i*SEQ:(i+1)*SEQ] for i in idx]).cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model(input_ids=x, labels=x).loss/ACC
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step%100==0: print(f'code_{arm} step {step}/{CSTEPS} loss {loss.item()*ACC:.3f} {(time.time()-t)/step*CSTEPS/60:.0f} min/arm', flush=True)
        if step in CCK: cemit(arm, step, ceval(model))
    del model, opt, data, DATA_ARM; torch.cuda.empty_cache()
print('CODEDV DONE', f'{(time.time()-T0)/60:.0f} min', flush=True)
