from common import *
from scipy.stats import ttest_rel
rng=np.random.default_rng(2)
for name in M:
  H,last,S=arms(name); print(f'\n=== {name} ===')
  steps=sorted({s for (a,s) in S if a=='web25'})
  print('-- exposure curve (vs mean web21 at same step): dgap / dgpt / dhuman')
  for st in steps:
    X={a:S[(a,st)][:1800].reshape(900,2) for a in ['web21a','web21b','web25','synth']}
    w=(X['web21a']+X['web21b'])/2
    out=[]
    for a in ['web25','synth']:
      d=X[a]-w; out.append(f'{a}: {((d[:,0]-d[:,1])).mean():+.4f} / {d[:,1].mean():+.4f} / {d[:,0].mean():+.4f}')
    noise=((X['web21a'][:,0]-X['web21a'][:,1])-(X['web21b'][:,0]-X['web21b'][:,1])).mean()
    print(f'   step {st}: ',' | '.join(out),f'| noise a-b {noise:+.4f}')
  # sample efficiency: paired test web25 vs web21a with n questions; false alarm: web21b vs web21a
  g=lambda X:X[:,0]-X[:,1]
  print('-- detection power (one-sided paired t, p<0.05), 2000 subsamples')
  for n in [5,10,20,50,100]:
    res=[]
    for A,Bb in [('web25','web21a'),('synth','web21a'),('web21b','web21a')]:
      d=g(H[A])-g(H[Bb]); hit=0
      for _ in range(2000):
        i=rng.choice(900,n,replace=False); t=ttest_rel(d[i],np.zeros(n),alternative='greater'); hit+=t.pvalue<0.05
      res.append(f'{A}>{Bb}: {hit/20:.0f}%')
    print(f'   n={n:3d} ',' | '.join(res))
  # naive fraction readout (to show why it is invalid)
  w=(H['web21a']+H['web21b'])/2; d25=H['web25']-w; ds=H['synth']-w
  print('-- naive "synth-equivalent share" of web25: by gap %.0f%%, by dgpt %.0f%%, by dhuman %.0f%%'%(100*(g(d25)).mean()/(g(ds)).mean(),100*d25[:,1].mean()/ds[:,1].mean(),100*d25[:,0].mean()/ds[:,0].mean()))
