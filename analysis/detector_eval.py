from common import *
rng=np.random.default_rng(1)
B=[rng.integers(0,900,900) for _ in range(2000)]
for name in M:
  H,last,_=arms(name); print(f'\n=== {name} ===')
  ref=np.r_[H['web21a'][:,0],H['web21b'][:,0]]
  for fpr in [5,1]:
    thr=np.percentile(ref,fpr); print(f'-- threshold from web21 humans at FPR {fpr}%: BPB<{thr:.4f}')
    for a in ['base','web21a','web21b','web25','synth']:
      h,g=H[a][:,0],H[a][:,1]
      print(f'   {a:7s} FPR {np.mean(h<thr)*100:5.1f}  TPR {np.mean(g<thr)*100:5.1f}  AUROC {auc(-h,-g):.4f}  TPR@ownFPR{fpr} {np.mean(g<np.percentile(h,fpr))*100:5.1f}')
    w21=lambda x:(x(H['web21a'])+x(H['web21b']))/2
    for a in ['web25','synth']:
      dT=(H[a][:,1]<thr).astype(float)-w21(lambda X:(X[:,1]<thr).astype(float))
      dF=(H[a][:,0]<thr).astype(float)-w21(lambda X:(X[:,0]<thr).astype(float))
      cT=[dT[b].mean() for b in B]; cF=[dF[b].mean() for b in B]
      print(f'   {a} - web21: dTPR {dT.mean()*100:+.1f} [{np.percentile(cT,2.5)*100:+.1f},{np.percentile(cT,97.5)*100:+.1f}]  dFPR {dF.mean()*100:+.1f} [{np.percentile(cF,2.5)*100:+.1f},{np.percentile(cF,97.5)*100:+.1f}]')
  # per source AUROC, web21 mean vs web25
  for s in ['open_qa','wiki_csai','reddit_eli5']:
    m=SRC==s
    print('   src',s,' '.join(f'{a}:{auc(-H[a][m,0],-H[a][m,1]):.3f}' for a in ['web21a','web25','synth']))
  # differential detector: how much a text got easier after web25 vs web21
  w=(H['web21a']+H['web21b'])/2
  for nm,X in [('web25',H['web25']),('synth',H['synth'])]:
    d=np.log(w/X)  # >0: text easier after X
    print(f'   DIFF detector log(BPB_web21/BPB_{nm}): AUROC {auc(d[:,0],d[:,1]):.3f}; mean human {d[:,0].mean():+.4f} gpt {d[:,1].mean():+.4f}; P(gpt drop>human drop, same q) {np.mean(d[:,1]>d[:,0])*100:.1f}%')
  # noise control: web21b vs web21a as "differential"
  d=np.log(H['web21a']/H['web21b']); print(f'   DIFF control web21a/web21b: AUROC {auc(d[:,0],d[:,1]):.3f}')
  # base vs web21: does continued pretraining alone shift threshold
