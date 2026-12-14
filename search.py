import os, json, gzip, hashlib, sys
from pathlib import Path
from core import SEED, build_index, doc_lengths, bm25_score, L2, cosin, conv, rrf_score
import numpy as np


def load(demo=False):
    raw = gzip.open('sample.jsonl.gz').read()
    assert hashlib.sha256(raw).hexdigest() == '51d423481fc17e849ab3f4c1d12e2b70fa44e17f44113d960abe70824c55ef8a'
    corpus = {v['doc_id']:v for v in map(json.loads,raw.splitlines())}
    docs = {d:v['title']+' '+v['abstract'] for d,v in corpus.items()}
    if demo: return corpus,docs,None
    index, lengths = build_index(docs), doc_lengths(docs)
    avg = sum(lengths.values()) / len(docs)
    def bm(q):
        return bm25_score(docs,q,100,index=index,dl=lengths,avgdl=avg)
    return corpus, docs, bm


def neural(docs, rebuild=False):
    import torch
    from sentence_transformers import SentenceTransformer, CrossEncoder
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41',device='cpu')
    ce = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2',revision='233902d25c440f23af6f7d6e94d2946bac0bee0a',max_length=512,device='cpu')
    ids = list(docs)
    if rebuild or not Path('vectors.npy').exists():
        np.save('vectors.npy',model.encode(list(docs.values()),batch_size=64,show_progress_bar=True))
    X = L2(np.load('vectors.npy'))
    assert X.shape == (len(ids),384)
    def run(q,base,compare=True):
        """В демо используется только Dense. В эксперименте сравниваем семь вариантов."""
        v = L2(model.encode([q],show_progress_bar=False))[0]
        dense = cosin(v,X,ids,100)
        hybrid = rrf_score(base,dense)[:100] if compare else []
        alt = conv(base,dense) if compare else []
        # Одна оценка CE для каждой уникальной пары, одинаковая во всех вариантах.
        pool = list(dict.fromkeys(d for d,_ in dense+base))
        scores = dict(zip(pool,ce.predict([(q,docs[d]) for d in pool],batch_size=16,show_progress_bar=False)))
        def rerank(rank):
            return sorted([d for d,_ in rank],key=lambda d:(-scores[d],d))
        if not compare: return v,{"DenseCE":rerank(dense),"Dense":[d for d,_ in dense]}
        return v, dict(
            BM25=[d for d, _ in base],
            Dense=[d for d, _ in dense],
            RRF=[d for d, _ in hybrid],
            BM25CE=rerank(base),
            RRFCE=rerank(hybrid),
            ConvCE=rerank(alt),
            DenseCE=rerank(dense),
        )
    return X,run

if __name__=='__main__':
    import textwrap
    print("Изобрети это заново  •  Загружаю 50 000 патентов и модели…")
    corpus, docs, _ = load(demo=True)
    X,run = neural(docs)
    while True:
        try: q=input("\nЗапрос на английском (Enter — выход) > ").strip()
        except EOFError: break
        if not q: break
        _,r=run(q,[],False)
        for i,d in enumerate(r['DenseCE'][:10],1):
            print(f"\n{i:2}. {corpus[d]['title']}   ·   {d}")
            if i<=3:
                print(textwrap.fill(corpus[d]['abstract'],94,initial_indent="    ",subsequent_indent="    "))
            print('    https://patents.google.com/patent/'+d+'/en')
