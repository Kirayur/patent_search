import argparse
from experiment import variants
from search import load, neural
p=argparse.ArgumentParser()
p.add_argument('query')
p.add_argument('--method',choices=['Dense','DenseCE','Mix25','Mix50','Mix75'],default='DenseCE')
a=p.parse_args()
corpus,docs,_=load(demo=True)
_,run=neural(docs)
_,rank=run(a.query,[],False)
for i,d in enumerate(variants(rank)[a.method][:10],1):
    print(i,d,corpus[d]['title'])
