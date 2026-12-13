from common import *
rng=np.random.default_rng(4)
A=['base','web21a','web21b','web25','synth']
def share(H,qi,gi,k):
  # corpus: human answers of questions qi + ChatGPT answers of questions gi; keep k% lowest BPB
  s=np.r_[H[qi,0],H[gi,1]]; y=np.r_[np.zeros(len(qi)),np.ones(len(gi))]
  n=int(round(len(s)*k/100)); keep=np.argsort(s)[:n]; return y[keep].mean()
for name in M:
  H,last,_=arms(name); print(f'\n=== {name} ===')
  for prev in [50,10,2]:
    for k in [10,30,50]:
      vals={a:[] for a in A}
      for b in range(1000):
        q=rng.integers(0,900,900)
        g=q[:int(900*prev/(100-prev))] if prev<50 else q
        for a in A: vals[a].append(share(H[a],q,g,k))
      V={a:np.array(v) for a,v in vals.items()}; w=(V['web21a']+V['web21b'])/2
      pt=lambda a:f'{V[a].mean()*100:5.1f}'
      d=lambda a:f'{(V[a]-w).mean()*100:+.1f} [{np.percentile(V[a]-w,2.5)*100:+.1f},{np.percentile(V[a]-w,97.5)*100:+.1f}]'
      print(f' prev {prev:2d}% keep {k:2d}%: AI share base {pt("base")} | web21 a/b {pt("web21a")}/{pt("web21b")} | web25 {pt("web25")} d {d("web25")} | synth {pt("synth")} d {d("synth")} | noise b-a {(V["web21b"]-V["web21a"]).mean()*100:+.1f}')
