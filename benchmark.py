"""Measure IVF versus exact dense retrieval on the same 60 questions."""
import json
import numpy as np
from evaluate import queries, benchmark
from search import load, L2, cosin
from sentence_transformers import SentenceTransformer
import torch

torch.set_num_threads(4)
_,docs,_=load(demo=True)
ids=list(docs)
model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41',device='cpu')
X=L2(np.load('vectors.npy'))
V=L2(model.encode(list(queries.values()),batch_size=1))
ranks=json.load(open('results/rankings.json'))
for q,v in zip(queries,V):
    assert [d for d,_ in cosin(v,X,ids,10)]==ranks[q]['Dense'][:10],q
benchmark(X,V,ids,ranks)
