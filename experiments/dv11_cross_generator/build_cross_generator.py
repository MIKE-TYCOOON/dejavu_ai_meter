# Builds dv11_cross_generator.ipynb: AI-meter cross-generator test (Llama-3-70B-Instruct text mixed into web21).
# Cells reused 1:1 from the dv8 seed-2 notebook (GPU check, code data, HC3, eval, M4). See PREREG_cross_generator.md.
import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import json
src=json.load(open(find_nb('dv8_ai_meter_seed2_binoculars_results.ipynb')))  # only cell sources are reused
C=[''.join(c['source']) for c in src['cells']]
gpu_cell, pip_cell, code_cell, hc3_cell, eval_cell, m4_cell = C[1], C[2], C[3], C[4], C[6], C[7]
assert 'T4' in gpu_cell and 'code_data' in code_cell and 'Hello-SimpleAI/HC3' in hc3_cell and 'def eval_bpb' in eval_cell and 'SECOND' in m4_cell

md = r"""# Déjà vu dv11: cross-generator test of the AI-meter (Llama-3-70B-Instruct)
**Just Run all.** GPU: **A100** (L4 works but is ~2.5× slower). On a T4 the notebook stops in the first cell.

6 branches of Pythia-410M-deduped, 20M tokens each (dv8 recipe unchanged):
`xl05_s0`, `xl15_s0`, `xl05_s2`, `xl15_s2` (5% and 15% of tokens are Llama-3-70B-Instruct answers from Magpie-Pro-300K-Filtered, the rest web21),
then `cal000_s0`, `cal000_s2` (the 100% web21 base repeated in the same run). Pre-registration: PREREG_cross_generator.md.
Results: lines `SCORES|<arm>|<step>|b64gz`. At the end: File → Download → Download .ipynb. Drive and HF_TOKEN are not needed."""

settings = r"""# ---- settings and data (dv8 recipe; loads only web21 + Llama + held-out eval sets) ----
BASE='EleutherAI/pythia-410m-deduped'
TOK=20_000_000
SEQ=1024; MB=8; ACC=4
LR=1e-4; WARM=100
RUNS=[(0,'xl05',{'llama':0.05,'web21':0.95}),(0,'xl15',{'llama':0.15,'web21':0.85}),
      (2,'xl05',{'llama':0.05,'web21':0.95}),(2,'xl15',{'llama':0.15,'web21':0.85}),
      (0,'cal000',{'web21':1.0}),(2,'cal000',{'web21':1.0})]
SKIP_ARMS=set()   # to resume after a disconnect: names of arms already done, e.g. {'xl05_s0'}
WEB21=[f'datasets/HuggingFaceFW/fineweb/data/CC-MAIN-2021-10/004_000{i:02d}.parquet' for i in range(10,20)]
LLAMA_TRAIN='datasets/Magpie-Align/Magpie-Pro-300K-Filtered/data/train-00000-of-00003.parquet'
LLAMA_HELD='datasets/Magpie-Align/Magpie-Pro-300K-Filtered/data/train-00002-of-00003.parquet'
import numpy as np, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
fs=HfFileSystem(token=False)
tok=AutoTokenizer.from_pretrained(BASE)
EOS=tok.eos_token_id
def load_docs(files, need):
    out=[]; n=0
    for f in files:
        try: pf=pq.ParquetFile(fs.open(f,'rb'))
        except Exception as e: print('skip',f,repr(e)[:150]); continue
        for b in pf.iter_batches(batch_size=2000, columns=['text']):
            texts=[t for t in b.column('text').to_pylist() if t]
            for ids in tok(texts, add_special_tokens=False)['input_ids']:
                out.append(np.array(ids+[EOS],dtype=np.uint16)); n+=len(ids)+1
            if n>=need: return out
    raise RuntimeError(f'not enough tokens: {n}')
def llama_texts(f):
    conv=pq.read_table(fs.open(f,'rb'), columns=['conversations']).column('conversations').to_pylist()
    texts=[m['value'] for c in conv for m in c if m['from']=='gpt' and m['value'] and len(m['value'])>200]
    random.Random(1234).shuffle(texts); return texts
def load_llama(need):
    texts=llama_texts(LLAMA_TRAIN); out=[]; n=0
    for k in range(0, len(texts), 2000):
        for ids in tok(texts[k:k+2000], add_special_tokens=False)['input_ids']:
            out.append(np.array(ids+[EOS],dtype=np.uint16)); n+=len(ids)+1
        if n>=need: return out, len(texts)
    raise RuntimeError(f'not enough llama tokens: {n}')
DOCS={}
t=time.time(); DOCS['llama'],_nl=load_llama(int(0.15*(TOK+SEQ))+200_000)
print(f'llama: {len(DOCS["llama"])} docs used of {_nl} answers, mean {np.mean([len(d) for d in DOCS["llama"]]):.0f} tok/doc, {time.time()-t:.0f}s', flush=True)
t=time.time(); DOCS['web21']=load_docs(WEB21, TOK+SEQ+200_000); print(f'web21: {len(DOCS["web21"])} docs, {time.time()-t:.0f}s', flush=True)
# held-out eval sets (manipulation check): 300 Llama answers from another shard, 300 UltraChat gpt-3.5 answers from train_sft-00002
LL_HO=[x.strip()[:1500] for x in llama_texts(LLAMA_HELD)[:300]]
_uc=fs.glob('datasets/HuggingFaceH4/ultrachat_200k/data/train_sft-00002-*.parquet'); print('ultrachat held-out file:', _uc)
_ucm=pq.read_table(fs.open(_uc[0],'rb'), columns=['messages']).column('messages').to_pylist()
_uct=[m['content'] for c in _ucm for m in c if m['role']=='assistant' and m['content'] and len(m['content'])>200]
random.Random(1234).shuffle(_uct); UC_HO=[x.strip()[:1500] for x in _uct[:300]]
print('held-out: llama', len(LL_HO), '| ultrachat', len(UC_HO), flush=True)
def take(docs, ntok):
    out=[]; n=0
    for d in docs:
        if n>=ntok: break
        out.append(d); n+=len(d)
    return out
def make_mix(spec):
    need=TOK+SEQ; d=[]
    for src,fr in spec.items():
        part=take(DOCS[src], int(need*fr)+1); d+=part
        print(f'  {src}: {sum(len(x) for x in part)/need*100:.2f}% of tokens', flush=True)
    random.Random(SEED_MIX).shuffle(d)
    a=np.concatenate(d); assert len(a)>=need, len(a)
    return a[:need]"""

xeval = r"""# ---- EVAL tail: held-out Llama and UltraChat (after HC3, code and M4; old indices unchanged) ----
N_PREV=len(EVAL)
assert N_PREV==len(hc)+len(code_data)+len(SECOND), N_PREV
EVAL=EVAL+LL_HO+UC_HO
print('EVAL:', N_PREV, '+', len(LL_HO), 'llama +', len(UC_HO), 'ultrachat =', len(EVAL))
print(f'META|eval_index|hc3=0:{len(hc)}|code={len(hc)}:{len(hc)+len(code_data)}|m4={len(hc)+len(code_data)}:{N_PREV}|llama={N_PREV}:{N_PREV+len(LL_HO)}|ultrachat={N_PREV+len(LL_HO)}:{len(EVAL)}')
_emit_m4=emit
def emit(arm, step, b):
    _emit_m4(arm, step, b)
    print(f'{arm} step {step}: held-out BPB llama {np.mean(b[N_PREV:N_PREV+len(LL_HO)]):.4f} | ultrachat {np.mean(b[N_PREV+len(LL_HO):]):.4f}', flush=True)"""

train = r"""# ---- continued pretraining of 6 branches (as dv8, seeds 0 and 2) ----
torch.backends.cuda.matmul.allow_tf32=True
STEPS=TOK//(SEQ*MB*ACC); CKPT={STEPS//2, STEPS}
print(f'META|train|steps={STEPS}|runs={[f"{a}_s{s}" for s,a,_ in RUNS]}', flush=True)
T_ALL=time.time()
for SEED,arm0,spec in RUNS:
    SEED_MIX=SEED; arm=f'{arm0}_s{SEED}'
    if arm in SKIP_ARMS: print('skip', arm); continue
    try:
        t_arm=time.time()
        DATA_ARM=make_mix(spec); print(f'{arm}: {spec}, {len(DATA_ARM)/1e6:.1f}M tokens', flush=True)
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
        print(f'TIMING|{arm}|{(time.time()-t_arm)/60:.1f} min | total {(time.time()-T_ALL)/3600:.2f} h', flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(f'ARM FAIL|{arm}|{repr(e)[:300]}', flush=True)
    finally:
        for _v in ['model','opt','data','DATA_ARM']:
            if _v in globals(): del globals()[_v]
        torch.cuda.empty_cache()
print('TRAIN DONE', flush=True)"""

final = r"""print('ALL DONE. File -> Download -> Download .ipynb. Then Runtime -> Disconnect and delete runtime.')"""

cells=[('markdown',md),('code',gpu_cell),('code',pip_cell),('code',code_cell),('code',hc3_cell),('code',settings),
       ('code',eval_cell),('code',m4_cell),('code',xeval),('code',train),('code',final)]
nb={'nbformat':4,'nbformat_minor':0,'metadata':{'colab':{'provenance':[],'gpuType':'A100','machine_shape':'hm'},
    'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python'},'accelerator':'GPU'},
    'cells':[]}
for t,sx in cells:
    c={'cell_type':t,'metadata':{},'source':sx.splitlines(True)}
    if t=='code': c.update({'execution_count':None,'outputs':[]})
    nb['cells'].append(c)
out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'dv11_cross_generator.ipynb')
json.dump(nb, open(out,'w'), ensure_ascii=False)
print('wrote', out)
