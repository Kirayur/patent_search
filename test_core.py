import numpy as np
from core import build_index,bm25_score,rrf_score,conv,build_ivf,ivf_score,L2
from evaluate import metrics,judgments,queries
import json
docs={'a':'cat cat','b':'cat car','c':'rat'}
assert build_index(docs)['cat']=={'a':2,'b':1}
assert bm25_score(docs,'cat',2)[0][0]=='a'
assert bm25_score(docs,'zzz',2)==[]
assert metrics(['x','y'],{'x':0,'y':2,'z':1})[1:]==[0.25,0.5]
assert metrics(['y','z'],{'y':2,'z':1})==[1,1,1]
assert metrics(['x'],{'x':0})==[0,0,0]
a=[('a',9),('b',2)]; b=[('b',3),('c',1)]
assert rrf_score(a,b)[0][0]=='b'
assert conv(a,b)==conv([(d,10*s+1) for d,s in a],b)
x=L2(np.random.default_rng(42).normal(size=(100,8)))
centers,lists=build_ivf(x,nlist=4)
assert ivf_score(x[0],x,list(range(100)),centers,lists,4)[0]==list(np.argsort(-(x@x[0]))[:10])
r=json.load(open('results/rankings.json'))
rel=judgments()
for q in queries:
    assert {d for a in r[q].values() for d in a[:10]}==set(rel[q])
    assert all(len(set(a))==100 for a in r[q].values())
print('OK')

for q, lists in r.items():
    for method in ('BM25', 'Dense', 'RRF'):
        assert set(lists[method]) == set(lists[method + 'CE'])
    assert set(lists['ConvCE']) <= set(lists['Dense']) | set(lists['BM25'])
    assert len(lists) == 10
print('Проверены все 10 вариантов и состав кандидатов на каждом запросе.')
