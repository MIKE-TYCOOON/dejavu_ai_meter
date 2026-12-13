# Builds dv10_filter_pilot.ipynb: anti-deja-vu filter pilot (prereg PREREG_filter.md).
# Reuses data/eval cells from dv9 (experiments/dv9_genre_control/) and the GPU check + Binoculars formula from the dv8 seed-2 notebook.
import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import json
src=json.load(open(find_nb('dv9_genre_control_results.ipynb')))  # only cell sources are reused
C=[''.join(c['source']) for c in src['cells']]
code_cell, hc3_cell, eval_cell, m4_cell = C[2], C[3], C[7], C[8]
assert 'code_data=json.loads' in code_cell and 'Hello-SimpleAI/HC3' in hc3_cell and 'def eval_bpb' in eval_cell and 'SECOND=json.loads' in m4_cell

md = r"""# Déjà vu dv10: anti-déjà vu filter (pilot)
**Just Run all.** GPU: **A100**, **G4** or **L4** (NOT T4: the first cell stops on a T4). `HF_TOKEN` popup → **Cancel**. Drive is not needed.

Question: if we remove the 25% most "AI-like" pages from the 2025 web (within topic clusters), then after continued pretraining
(a) does the human−ChatGPT gap roll back to the web21 level and (b) does the model get better on human text than after removing a random 25%?
- scorer **ours**: loss difference of two Pythia-160M (one tuned on UltraChat ChatGPT answers, the other on 2021 web);
- scorer **det**: Binoculars formula on the pair Qwen2.5-1.5B / Qwen2.5-1.5B-Instruct;
- Pythia-410M arms, 20M tokens: `r` (random 25%), `f` (ours), `d` (det), seeds 0 and 1.

Prereg: PREREG_filter.md. At the end: **File → Download → Download .ipynb**, then **Runtime → Disconnect and delete runtime**."""

gpu_cell = r"""# ---- 0. GPU CHECK: the notebook stops on a T4 / without a GPU ----
import subprocess, shutil
out = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip() if shutil.which('nvidia-smi') else ''
print('GPU:', out or 'NO GPU')
if not out:
    raise RuntimeError('STOP: no GPU. Runtime -> Change runtime type -> A100 (or G4 / L4), then Run all again.')
GPU_NAME, GPU_MEM = out.split(',')[0].strip(), int(out.split(',')[1])
if 'T4' in GPU_NAME:
    raise RuntimeError('STOP: this is a T4, we do not run on it. Runtime -> Disconnect and delete runtime, then Change runtime type -> A100 (or G4 / L4), then Run all.')
print(f'OK: {GPU_NAME}, {GPU_MEM} MiB')"""

pip_cell = r"""!pip -q install -U transformers accelerate"""

settings = r"""# ---- settings and data ----
BASE='EleutherAI/pythia-410m-deduped'; SMALL='EleutherAI/pythia-160m-deduped'
TOK=20_000_000
SEQ=1024; MB=8; ACC=4
LR=1e-4; WARM=100
POOL=28_000_000                # web25: after removing 25%, ~21M >= 20M remain
NEED=TOK+SEQ
FRAC=0.25; K_CLUST=50; SC_TOK=256
SC_TRAIN=6_000_000             # tokens for each scorer model
WEB25=[f'datasets/HuggingFaceFW/fineweb/data/CC-MAIN-2025-26/004_000{i:02d}.parquet' for i in range(10,20)]
WEB21_TRAIN=['datasets/HuggingFaceFW/fineweb/data/CC-MAIN-2021-10/004_00030.parquet']
WEB21_HELD=['datasets/HuggingFaceFW/fineweb/data/CC-MAIN-2021-10/004_00031.parquet']
WEB25_HELD=['datasets/HuggingFaceFW/fineweb/data/CC-MAIN-2025-26/004_00030.parquet']
GPT_FILES=['datasets/HuggingFaceH4/ultrachat_200k/data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet']
import numpy as np, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
fs=HfFileSystem(token=False)
tok=AutoTokenizer.from_pretrained(BASE)
EOS=tok.eos_token_id
def stream_texts(files, col='text'):
    for f in files:
        pf=pq.ParquetFile(fs.open(f,'rb'))
        for b in pf.iter_batches(batch_size=2000, columns=[col]):
            if col=='text':
                for t in b.column('text').to_pylist():
                    if t: yield t
            else:
                for conv in b.column('messages').to_pylist():
                    for m in conv:
                        if m['role']=='assistant' and m['content'] and len(m['content'])>200: yield m['content']
def load_tok(files, need=None, ndocs=None, col='text', keep_text=False):
    ids_out=[]; txt=[]; n=0; buf=[]
    def flush():
        nonlocal n
        for t,ids in zip(buf, tok(buf, add_special_tokens=False)['input_ids']):
            ids_out.append(np.array(ids+[EOS],dtype=np.uint16)); n+=len(ids)+1
            if keep_text: txt.append(t[:4000])
        buf.clear()
    for t in stream_texts(files, col):
        buf.append(t)
        if len(buf)==1000:
            flush()
            if (need and n>=need) or (ndocs and len(ids_out)>=ndocs): break
    if buf: flush()
    if ndocs: ids_out=ids_out[:ndocs]; txt=txt[:ndocs]
    if need: assert n>=need, (files, n, need)
    return ids_out, txt
t=time.time()
POOL_IDS, POOL_TXT = load_tok(WEB25, need=POOL, keep_text=True); LEN=np.array([len(d) for d in POOL_IDS])
print(f'web25 pool: {len(POOL_IDS)} docs, {LEN.sum()/1e6:.1f}M tok, {time.time()-t:.0f}s', flush=True)
W21_IDS,_ = load_tok(WEB21_TRAIN, need=SC_TRAIN); GPT_IDS,_ = load_tok(GPT_FILES, need=SC_TRAIN, col='messages')
H21_IDS, H21_TXT = load_tok(WEB21_HELD, ndocs=5500, keep_text=True)
_, H25_TXT = load_tok(WEB25_HELD, ndocs=500, keep_text=True)
print(f'scorer train: web21 {sum(map(len,W21_IDS))/1e6:.1f}M, chatgpt {sum(map(len,GPT_IDS))/1e6:.1f}M | held-out web21 {len(H21_IDS)} docs, web25 {len(H25_TXT)} docs | {time.time()-t:.0f}s', flush=True)
# 500 web21-heldout docs for BPB eval, the other 5000 = reference distribution of 2021 scores
HELD21_EVAL=[x for x in H21_TXT[:500]]; REF21_IDS=H21_IDS[500:]; REF21_TXT=H21_TXT[500:]"""

eval_extra = r"""# ---- append held-out web to EVAL (at the very end: old HC3 / code / M4 indices do not change) ----
N_M4END=len(EVAL)
EVAL=EVAL+HELD21_EVAL+H25_TXT
print('EVAL total', len(EVAL), '| HC3', len(hc), 'code', len(code_data), 'M4', len(SECOND), 'web21-held', len(HELD21_EVAL), 'web25-held', len(H25_TXT))
_emit_m4=emit
def emit(arm, step, b):
    _emit_m4(arm, step, b)
    import statistics as s
    print(f'{arm} step {step}: held-out BPB web21 {s.mean(b[N_M4END:N_M4END+len(HELD21_EVAL)]):.4f} web25 {s.mean(b[N_M4END+len(HELD21_EVAL):]):.4f}', flush=True)"""

scorer = r"""# ---- scorer ours: two Pythia-160M (ChatGPT vs web21), score = NLL(M_21) - NLL(M_gpt) on the first 256 tokens ----
torch.backends.cuda.matmul.allow_tf32=True
def train_small(docs, seed, name, seq=512, mb=16, acc=2, lr=3e-4, warm=30):
    data=torch.from_numpy(np.concatenate(docs).astype(np.int64)); nseq=(len(data)-1)//seq
    steps=nseq//(mb*acc)
    torch.manual_seed(seed); m=AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.float32).cuda(); m.train()
    opt=torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9,0.95), weight_decay=0.1)
    sch=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1,(s+1)/warm)*(0.1+0.9*0.5*(1+math.cos(math.pi*min(s,steps)/steps))))
    perm=torch.randperm(nseq, generator=torch.Generator().manual_seed(seed)); p=0; t=time.time()
    for step in range(1,steps+1):
        for _ in range(acc):
            idx=perm[p:p+mb].tolist(); p+=mb
            x=torch.stack([data[i*seq:(i+1)*seq] for i in idx]).cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=m(input_ids=x, labels=x).loss/acc
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
    print(f'scorer {name}: {steps} steps, last loss {loss.item()*acc:.3f}, {time.time()-t:.0f}s', flush=True)
    m.eval(); return m
@torch.no_grad()
def nll_tok(m, seqs, bs=64):
    # seqs: list of token arrays; mean NLL per token over the first SC_TOK tokens (EOS prefix)
    seqs=[np.concatenate([[EOS], s[:SC_TOK]]).astype(np.int64) for s in seqs]
    order=np.argsort([len(s) for s in seqs]); out=np.zeros(len(seqs))
    for k in range(0,len(order),bs):
        ids=order[k:k+bs]; L=max(len(seqs[i]) for i in ids)
        x=torch.zeros(len(ids),L,dtype=torch.long); msk=torch.zeros(len(ids),L)
        for r,i in enumerate(ids): x[r,:len(seqs[i])]=torch.from_numpy(seqs[i]); msk[r,:len(seqs[i])]=1
        x=x.cuda(); msk=msk.cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16): lg=m(input_ids=x, attention_mask=msk).logits[:,:-1].float()
        ce=torch.nn.functional.cross_entropy(lg.transpose(1,2), x[:,1:], reduction='none')*msk[:,1:]
        out[ids]=(ce.sum(1)/msk[:,1:].sum(1).clamp(min=1)).cpu().numpy()
    return out
def tok_texts(texts): return [np.array(i,dtype=np.uint16) for i in tok(texts, add_special_tokens=False)['input_ids']]
HC3_TXT=[h['text'] for h in hc]; M4_TXT=[d['text'] for d in SECOND]
SETS={'pool':POOL_IDS, 'ref21':REF21_IDS, 'hc3':tok_texts(HC3_TXT), 'm4':tok_texts(M4_TXT)}
NLL={}
for name,docs in [('m21',W21_IDS),('mgpt',GPT_IDS)]:
    m=train_small(docs, 0, name)
    for s,v in SETS.items(): NLL[(name,s)]=nll_tok(m, v)
    del m; torch.cuda.empty_cache()
OURS={s: NLL[('m21',s)]-NLL[('mgpt',s)] for s in SETS}
for s in SETS: print(f'OURS {s}: n={len(OURS[s])} mean {OURS[s].mean():+.4f} q25 {np.percentile(OURS[s],25):+.4f} q75 {np.percentile(OURS[s],75):+.4f}')
print('SCORES|ours|0|'+base64.b64encode(gzip.compress(json.dumps({s:OURS[s].round(4).tolist() for s in SETS}).encode())).decode())
del W21_IDS, GPT_IDS"""

bino = r"""# ---- scorer det: Binoculars (formulas 1:1 with github.com/ahans30/Binoculars), small pair Qwen2.5-1.5B / -Instruct, 256 tokens ----
import gc; gc.collect(); torch.cuda.empty_cache()
from transformers import AutoTokenizer as _AT, AutoModelForCausalLM as _AM
btok=_AT.from_pretrained('Qwen/Qwen2.5-1.5B', token=False)
if not btok.pad_token: btok.pad_token=btok.eos_token
btok.padding_side='right'
obs=_AM.from_pretrained('Qwen/Qwen2.5-1.5B', dtype=torch.bfloat16, device_map={'':0}, token=False).eval()
perf=_AM.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct', dtype=torch.bfloat16, device_map={'':0}, token=False).eval()
ce_fn=torch.nn.CrossEntropyLoss(reduction='none'); sm_fn=torch.nn.Softmax(dim=-1)
BBS=32 if GPU_MEM>=70000 else 16 if GPU_MEM>=38000 else 8
@torch.inference_mode()
def bino_batch(texts):
    enc=btok(texts, return_tensors='pt', padding='longest' if len(texts)>1 else False, truncation=True, max_length=SC_TOK, return_token_type_ids=False).to('cuda:0')
    ol=obs(**enc).logits.float(); pl=perf(**enc).logits.float()
    sl=pl[..., :-1, :].contiguous(); lab=enc.input_ids[..., 1:].contiguous(); am=enc.attention_mask[..., 1:].contiguous()
    ppl=((ce_fn(sl.transpose(1,2), lab)*am).sum(1)/am.sum(1)).cpu().numpy()
    V=ol.shape[-1]; T=pl.shape[-2]
    pp=sm_fn(ol).view(-1,V); qs=pl.view(-1,V)
    ce=ce_fn(input=qs, target=pp).view(-1,T)
    pm=enc.attention_mask.type(torch.uint8)
    xppl=((ce*pm).sum(1)/pm.sum(1)).cpu().numpy()
    return ppl/xppl
def bino_run(texts):
    t=time.time(); order=np.argsort([len(x) for x in texts]); res=np.zeros(len(texts))
    for k in range(0,len(order),BBS):
        ids=order[k:k+BBS]; res[ids]=bino_batch([texts[i][:2000] for i in ids])
    print(f'  bino {len(texts)} texts {time.time()-t:.0f}s', flush=True); torch.cuda.empty_cache(); return res
BTXT={'pool':POOL_TXT, 'ref21':REF21_TXT, 'hc3':HC3_TXT, 'm4':M4_TXT}
DET={}
for s,v in BTXT.items(): DET[s]=-bino_run(v)     # higher = "looks like AI"
for s in BTXT: print(f'DET {s}: mean bino {(-DET[s]).mean():.4f} | flagged (<0.9015) {np.mean(-DET[s]<0.9015)*100:.1f}%')
print('SCORES|det|0|'+base64.b64encode(gzip.compress(json.dumps({s:DET[s].round(4).tolist() for s in BTXT}).encode())).decode())
del obs, perf; gc.collect(); torch.cuda.empty_cache()"""

select = r"""# ---- topic clusters + choice of pages to remove + scorer diagnostics ----
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
from scipy.stats import spearmanr
t=time.time()
X=TfidfVectorizer(max_features=30000, sublinear_tf=True, stop_words='english', min_df=3).fit_transform([x[:2000] for x in POOL_TXT])
CL=MiniBatchKMeans(n_clusters=K_CLUST, random_state=0, batch_size=4096, n_init=3).fit_predict(X)
print(f'clusters: {K_CLUST}, sizes min {np.bincount(CL).min()} max {np.bincount(CL).max()}, {time.time()-t:.0f}s', flush=True)
def removal(key):
    # inside each cluster remove the documents with the largest key until FRAC of the cluster tokens is reached
    rm=np.zeros(len(LEN),bool)
    for c in range(K_CLUST):
        idx=np.nonzero(CL==c)[0]; idx=idx[np.argsort(-key[idx], kind='stable')]
        lim=FRAC*LEN[idx].sum(); cum=np.cumsum(LEN[idx])
        rm[idx[:np.searchsorted(cum, lim)+1]]=True
    return rm
RM={'f':removal(OURS['pool']), 'd':removal(DET['pool'])}
for s in [0,1]: RM[f'r{s}']=removal(np.random.default_rng(500+s).random(len(LEN)))
for k,v in RM.items(): print(f'remove {k}: {v.mean()*100:.1f}% docs, {LEN[v].sum()/LEN.sum()*100:.1f}% tok, mean len removed {LEN[v].mean():.0f} kept {LEN[~v].mean():.0f}')
def auroc(pos, neg):
    from scipy.stats import rankdata
    r=rankdata(np.concatenate([pos,neg])); return (r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
diag={}
for nm,S in [('ours',OURS),('det',DET)]:
    for ds in ['hc3','m4']:
        v=S[ds].reshape(-1,2)   # [:,0]=human, [:,1]=chatgpt
        diag[f'{nm}_{ds}_auroc']=auroc(v[:,1],v[:,0]); diag[f'{nm}_{ds}_pairacc']=float(np.mean(v[:,1]>v[:,0]))
    q=np.percentile(S['ref21'],75); diag[f'{nm}_web25_above_q75_web21']=float(np.mean(S['pool']>q))
    q=np.percentile(S['ref21'],95); diag[f'{nm}_web25_above_q95_web21']=float(np.mean(S['pool']>q))
diag['spearman_ours_det_pool']=float(spearmanr(OURS['pool'],DET['pool']).correlation)
diag['jaccard_removed_f_d']=float((RM['f']&RM['d']).sum()/(RM['f']|RM['d']).sum())
diag['jaccard_removed_r0_r1']=float((RM['r0']&RM['r1']).sum()/(RM['r0']|RM['r1']).sum())
for k,v in diag.items(): print(f'DIAG {k}: {v:.3f}')
for nm,S in [('ours',OURS),('det',DET)]:
    print(f'\nTop-8 most "AI-like" web25 pages by {nm}:')
    for i in np.argsort(-S['pool'])[:8]: print(f'  [{S["pool"][i]:+.3f}] '+POOL_TXT[i][:160].replace('\n',' '))
print('DIAG|all|'+base64.b64encode(gzip.compress(json.dumps({'diag':diag,'cl':CL.tolist(),'len':LEN.tolist()}).encode())).decode())
del X, POOL_TXT, BTXT
def build_arm(kind, seed):
    rm=RM['f'] if kind=='f' else RM['d'] if kind=='d' else RM[f'r{seed}']
    keep=np.nonzero(~rm)[0].tolist(); random.Random(seed).shuffle(keep)
    a=np.concatenate([POOL_IDS[i] for i in keep]); assert len(a)>=NEED, len(a)
    return a[:NEED]"""

train = r"""# ---- continued pretraining of Pythia-410M arms (dv7/dv8/dv9 recipe unchanged) ----
POINTS=[('r_s0','r',0),('f_s0','f',0),('d_s0','d',0),('r_s1','r',1),('f_s1','f',1),('d_s1','d',1)]
SKIP_ARMS=set()          # e.g. {'d_s1'} if compute units run short
STEPS=TOK//(SEQ*MB*ACC); CKPT={STEPS//2, STEPS}
for arm,kind,SEED in POINTS:
    if arm in SKIP_ARMS: print('skip', arm); continue
    try:
        DATA_ARM=build_arm(kind, SEED); print(f'{arm}: web25 minus 25% ({kind}), seed {SEED}, {len(DATA_ARM)/1e6:.1f}M tokens', flush=True)
        torch.manual_seed(SEED)
        model=AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).cuda(); model.train()
        opt=torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9,0.95), weight_decay=0.1)
        sched=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1,(s+1)/WARM)*(0.1+0.9*0.5*(1+math.cos(math.pi*min(s,STEPS)/STEPS))))
        data=torch.from_numpy(DATA_ARM.astype(np.int64)); nseq=(len(data)-1)//SEQ
        perm=torch.randperm(nseq, generator=torch.Generator().manual_seed(SEED)); p=0; t=time.time()
        for step in range(1,STEPS+1):
            for _ in range(ACC):
                idx=perm[p:p+MB].tolist(); p+=MB
                x=torch.stack([data[i*SEQ:(i+1)*SEQ] for i in idx]).cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=model(input_ids=x, labels=x).loss/ACC
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if step%100==0: print(f'{arm} step {step}/{STEPS} loss {loss.item()*ACC:.3f} {(time.time()-t)/step*STEPS/60:.0f} min/arm', flush=True)
            if step in CKPT: emit(arm, step, eval_bpb(model))
        del model, opt, data, DATA_ARM; torch.cuda.empty_cache()
    except Exception as e:
        import traceback; traceback.print_exc(); print(f'ARM FAIL|{arm}|'+repr(e)[:300], flush=True)
        for _v in ['model','opt','data','DATA_ARM']:
            if _v in globals(): del globals()[_v]
        torch.cuda.empty_cache()
print('DONE')"""

final = r"""print('ALL DONE. Now: File -> Download -> Download .ipynb and send the file. Then Runtime -> Disconnect and delete runtime (to stop spending compute units).')"""

cells=[('markdown',md),('code',gpu_cell),('code',pip_cell),('code',code_cell),('code',hc3_cell),('code',settings),
       ('code',eval_cell),('code',m4_cell),('code',eval_extra),('code',scorer),('code',bino),('code',select),('code',train),('code',final)]
nb={'nbformat':4,'nbformat_minor':0,'metadata':{'colab':{'provenance':[],'gpuType':'A100','machine_shape':'hm'},
    'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python'},'accelerator':'GPU'},
    'cells':[]}
for t,sx in cells:
    c={'cell_type':t,'metadata':{},'source':sx.splitlines(True)}
    if t=='code': c.update({'execution_count':None,'outputs':[]})
    nb['cells'].append(c)
out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'dv10_filter_pilot.ipynb')
json.dump(nb, open(out,'w'), ensure_ascii=False)
print('wrote', out)
