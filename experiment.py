"""Rebuild all candidate rankings without looking at labels."""
import json, sys
from pathlib import Path
from search import load, neural
from evaluate import queries
from core import SEED

def mix(first, second, w):
    # Weighted reciprocal ranks, one list of 100 documents per stage.
    scores = {d:(1-w)/(10+i) for i,d in enumerate(first,1)}
    for i,d in enumerate(second,1):
        scores[d] += w/(10+i)
    return sorted(scores,key=lambda d:(-scores[d],d))

def variants(r):
    for w in (25,50,75):
        r['Mix'+str(w)] = mix(r['Dense'],r['DenseCE'],w/100)
    return r

if __name__=='__main__':
    docs0, docs, bm = load()
    X, run = neural(docs)
    for q,t in queries.items():
        path=Path('results')/(q+'.json')
        if path.exists() and "--rebuild" not in sys.argv: continue
        _,r=run(t,bm(t))
        path.write_text(json.dumps(variants(r)))
        print(q,flush=True)
