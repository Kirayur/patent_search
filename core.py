import math
import re
import numpy as np

SEED = 20260605


def dot(a,b):
    # On Apple Accelerate, matmul may raise floating point flags even for finite products.
    with np.errstate(divide="ignore",over="ignore",invalid="ignore"):
        result = a @ b
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite dot product")
    return result


def tokenize(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9а-яё]+', ' ', text)
    return text.split()


def build_index(docs, tokenize_fn=tokenize):
    index = {}
    for doc_id, text in docs.items():
        for t in tokenize_fn(text):
            index.setdefault(t, {})
            index[t][doc_id] = index[t].get(doc_id, 0) + 1
    return index


def doc_lengths(docs, tokenize_fn=tokenize):
    lengths = {}
    for doc_id, text in docs.items():
        tokens = tokenize_fn(text)
        lengths[doc_id] = len(tokens)
    return lengths


def bm25_score(docs, query, k, k1=1.5, b=0.75, index=None, dl=None, avgdl=None, tokenize_fn=tokenize):
    if index is None:
        index = build_index(docs, tokenize_fn)
    N = len(docs)
    if dl is None:
        dl = doc_lengths(docs, tokenize_fn)
    if avgdl is None:
        avgdl = sum(dl.values()) / N
    scores = {}
    for t in tokenize_fn(query):
        post = index.get(t)
        if not post:
            continue
        df = len(post)
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        for doc_id, tf in post.items():
            denom = tf + k1 * (1 - b + b * dl[doc_id] / avgdl)
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (k1 + 1)) / denom
    rank = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return rank[:k]


def L2(x, epsilon = 1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), epsilon)


def cosin(quer_vec, doc_emb, doc_ids, top_n):
    sims = dot(doc_emb, quer_vec)
    top = np.argsort(-sims)[:top_n]        
    return [(doc_ids[i], float(sims[i])) for i in top]


def rrf_score(rank1, rank2, k=60, top=100):
    scores = {}
    for r in (rank1, rank2):
        for i, (doc_id, _) in enumerate(r[:top], start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + i)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def minmax(x):
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def conv(rank1, rank2, a=0.5):
    scores = {}
    for rank, weight in ((rank1, 1 - a), (rank2, a)):
        if not rank:
            continue
        vals = minmax(np.array([score for _, score in rank]))
        for (doc_id, _), score in zip(rank, vals):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight * score
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:100]


def build_ivf(doc_emb, nlist=64, train_size=4096, n_iter=8):
    rng = np.random.default_rng(SEED)
    train = doc_emb[rng.choice(len(doc_emb), min(train_size, len(doc_emb)), replace=False)]
    nlist = min(nlist, len(train))
    centers = train[rng.choice(len(train), nlist, replace=False)].copy()
    for _ in range(n_iter):
        labels = (dot(train, centers.T)).argmax(axis=1)
        for i in range(nlist):
            points = train[labels == i]
            if len(points):
                centers[i] = points.mean(axis=0)
        centers = L2(centers)

    assignments = np.empty(len(doc_emb), dtype=np.int32)
    for i in range(0, len(doc_emb), 4096):
        assignments[i:i + 4096] = (dot(doc_emb[i:i + 4096], centers.T)).argmax(axis=1)
    lists = [np.flatnonzero(assignments == i).astype(np.int32) for i in range(nlist)]
    return centers, lists


def ivf_score(quer_vec, doc_emb, doc_ids, centers, lists, nprobe, k=10):
    near = np.argsort(-(dot(centers, quer_vec)), kind="stable")[:nprobe]
    cand = np.concatenate([lists[i] for i in near])
    sims = dot(doc_emb[cand], quer_vec)
    top = cand[np.argsort(-sims, kind="stable")[:k]]
    return [doc_ids[i] for i in top], len(cand) + len(centers)
