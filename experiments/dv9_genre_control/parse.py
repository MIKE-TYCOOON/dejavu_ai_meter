import json,gzip,base64,re,sys,statistics as st
def scores(fn):
    nb=json.load(open(fn)); out={}
    for c in nb['cells']:
        for o in c.get('outputs',[]):
            txt=''.join(o.get('text',''))
            for m in re.finditer(r'SCORES\|([^|]+)\|(\d+)\|([A-Za-z0-9+/=]+)',txt):
                out[(m.group(1),int(m.group(2)))]=json.loads(gzip.decompress(base64.b64decode(m.group(3))))
    return out
if __name__=='__main__':
    for fn in sys.argv[1:]:
        S=scores(fn); print(fn, len(S)); 
        for k in sorted(S): print('  ',k,len(S[k]))
