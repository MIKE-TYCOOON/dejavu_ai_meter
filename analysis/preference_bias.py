from common import *
rng=np.random.default_rng(3)
B=[rng.integers(0,900,900) for _ in range(2000)]
A=['web21a','web21b','web25','synth']
for name in M:
  H,last,S=arms(name); print(f'\n=== {name} ===')
  w=(H['web21a']+H['web21b'])/2
  lr=lambda X:np.log(X[:,0]/X[:,1])
  print('-- continuous margin mean log(BPB_h/BPB_gpt), and delta vs web21 mean (paired bootstrap)')
  for a in ['base']+A:
    d=lr(H[a])-lr(w); c=[d[b].mean() for b in B]
    print(f'   {a:7s} {lr(H[a]).mean():.3f}  delta {d.mean():+.3f} [{np.percentile(c,2.5):+.3f},{np.percentile(c,97.5):+.3f}]')
  # near-tie matched pairs: human answer i vs ChatGPT answer j (different questions) that the BASE model finds equally hard
  hb,gb=H['base'][:,0],H['base'][:,1]
  for cal in [0.005,0.01]:
    hi=np.argsort(hb); used=set(); pairs=[]
    for i in hi:
      cand=[j for j in np.argsort(np.abs(gb-hb[i])) if j not in used and j!=i][:1]
      if cand and abs(gb[cand[0]]-hb[i])<cal: used.add(cand[0]); pairs.append((i,cand[0]))
    P=np.array(pairs); n=len(P)
    res=[]
    for a in A:
      pref=(H[a][P[:,1],1]<H[a][P[:,0],0])  # gpt has lower loss -> preferred
      p=pref.mean(); se=np.sqrt(p*(1-p)/n); res.append(f'{a} {p*100:.0f}% ±{1.96*se*100:.0f}')
    print(f'-- near-tie pairs (base |dBPB|<{cal}), n={n}: P(model prefers ChatGPT):',' | '.join(res))
  # same thing but ties defined on web21 mean, tested on web25/synth; control: ties on web21a tested on web21b
  def tie_test(ref,test,cal=0.01):
    h0,g0=ref[:,0],ref[:,1]; used=set(); pairs=[]
    for i in np.argsort(h0):
      j=np.argmin(np.where(np.isin(np.arange(900),list(used))|(np.arange(900)==i),9,np.abs(g0-h0[i])))
      if abs(g0[j]-h0[i])<cal: used.add(j); pairs.append((i,j))
    P=np.array(pairs); pref=(test[P[:,1],1]<test[P[:,0],0]); return len(P),pref.mean()
  for lab,ref,test in [('control web21a->web21b',H['web21a'],H['web21b']),('web21a->web25',H['web21a'],H['web25']),('web21b->web25',H['web21b'],H['web25']),('web21a->synth',H['web21a'],H['synth'])]:
    n,p=tie_test(ref,test); print(f'   ties on {lab}: n={n}, P(prefers ChatGPT) {p*100:.0f}% ±{1.96*np.sqrt(p*(1-p)/n)*100:.0f}')
