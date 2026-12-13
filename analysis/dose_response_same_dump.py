exec(open('dose_response_table.py').read().split("res={}")[0])
for ds in ['HC3','M4']:
  st=610; ref=get('mix000',st,ds); print(f'== {ds} 610 vs mix000 (same 2021 dump) ==')
  for a in ['mix010','mix025','mix050','mix100']:
    X=get(a,st,ds)-ref; print(f'  {a} dgap {(X[:,0]-X[:,1]).mean():+.4f} dgpt {X[:,1].mean():+.4f} dhuman {X[:,0].mean():+.4f}  log-ratio dgap {(np.log(get(a,st,ds)[:,0]/get(a,st,ds)[:,1])-np.log(ref[:,0]/ref[:,1])).mean():+.4f}')
