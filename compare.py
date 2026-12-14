import sys,json,gzip
import numpy as np
import evaluate as e
from evaluate import table,metrics,queries,judgments,SEED
from pathlib import Path
human='--human' in sys.argv
r={q:json.loads(Path('results',q+'.json').read_text()) for q in queries}
if human:
    e.out=Path('human_results')
    e.out.mkdir(exist_ok=True)
y=judgments('human.csv' if human else 'qrels.csv')
old=judgments('original.csv')
systems=list(r['q01'])
chosen=Path('candidate.txt').read_text().strip()
assert len(queries)==60 and chosen=='Mix75'
for q in queries:
    assert set(r[q])==set(systems)
    assert all(len(set(a[:10]))==10 for a in r[q].values())
    assert set(y[q])=={d for ids in r[q].values() for d in ids[:10]},q+' incomplete pool'
def score(q,s):
    ids=r[q][s]
    strict={d:int(k==2) for d,k in y[q].items()}
    top=max(y[q][d] for d in ids[:10])
    return [*metrics(ids,y[q]),int(top>0),metrics(ids,strict)[0],int(top==2)]
v={s:np.array([score(q,s) for q in queries]) for s in systems}
cols='nDCG10 MAP10 MRR10 Hit10 strict_nDCG10 full_hit10'
table('per_query','qid system '+cols.replace('MAP','AP').replace('MRR','RR'),([q,s,*v[s][i]] for i,q in enumerate(queries) for s in systems))
groups={'dev':slice(0,36),'test':slice(36,None),'all':slice(None)}
table('metrics','split system '+cols,([g,s,*a[b].mean(0)] for g,b in groups.items() for s,a in v.items()))
table('coverage','qid split zero partial full query',([q,'dev' if i<36 else 'test',*[list(y[q].values()).count(j) for j in range(3)],queries[q]] for i,q in enumerate(queries)))
for g,b in groups.items():
    yy=list(y.values())[b]
    print(g,sum(map(len,yy)),[sum(max(j.values())==k for j in yy) for k in range(3)])
def paired(a,b):
    d=v[a][36:,0]-v[b][36:,0]
    rng=np.random.default_rng(SEED)
    null=(rng.choice([-1,1],(100000,len(d)))*d).mean(1)
    p=(1+int((abs(null)>=abs(d.mean())-1e-12).sum()))/(1+len(null))
    ci=np.quantile(rng.choice(d,(50000,len(d))).mean(1),[.025,.975])
    return [a,b,d.mean(),*ci,p,sum(d>0),sum(d==0),sum(d<0)]
table('test_pairs','left right delta low95 high95 p wins ties losses',[paired(chosen,'DenseCE'),paired(chosen,'BM25'),paired('DenseCE','BM25'),paired('DenseCE','RRFCE')])
titles={v['doc_id']:v['title'] for v in map(json.loads,gzip.open('sample.jsonl.gz'))}
table('label_changes','qid doc_id before after title',([q,d,k,y[q][d],titles[d]] for q in old for d,k in old[q].items() if k!=y[q][d]))
(e.out/'rankings.json').write_text(json.dumps(r))
