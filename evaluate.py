import csv, json, math
from pathlib import Path
import numpy as np
from core import build_ivf, ivf_score, SEED
out=Path('results')
out.mkdir(exist_ok=True)
queries=dict(csv.reader(open('queries.tsv'),delimiter='\t'))


def judgments(path='qrels.csv'):
    rel={q:{} for q in queries}
    for q,d,y in list(csv.reader(open(path)))[1:]:
        assert d not in rel[q] and y in ('0','1','2')
        rel[q][d]=int(y)
    return rel


def metrics(ids,rel):
    # Только первые десять позиций. Знаменатели считаются по всему пулу.
    labels=[rel[d] for d in ids[:10]]
    def dcg(a):
        return sum((2**y-1)/math.log2(i+1) for i,y in enumerate(a,1))
    ideal=dcg(sorted(rel.values(),reverse=True)[:10])
    hits=[i for i,y in enumerate(labels,1) if y>0]
    positives=sum(y>0 for y in rel.values())
    ap=sum(j/i for j,i in enumerate(hits,1))/max(1,positives)
    return [dcg(labels)/ideal if ideal else 0,ap,1/hits[0] if hits else 0]


def table(name,columns,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def benchmark(X,V,ids,ranks):
    centers,lists=build_ivf(X)
    mem=X.nbytes+centers.nbytes+sum(a.nbytes for a in lists)
    rows=[['exact',1,len(ids),X.nbytes/2**20]]
    for n in (1,4,8,16,32,64):
        result=[ivf_score(v,X,ids,centers,lists,n) for v in V]
        recall=[len(set(found)&set(ranks[q]['Dense'][:10]))/10 for q,(found,_) in zip(queries,result)]
        rows.append([n,np.mean(recall),np.mean([w for _,w in result]),mem/2**20])
    table('ivf','nprobe recall10 dot_products MiB',rows)
