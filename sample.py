"""Optional extraction from the complete JSONL produced by the corpus notebook."""
import json, gzip, hashlib, random
from itertools import islice
from pathlib import Path
meta=json.load(open('manifest.json'))
rows=sorted(random.Random(meta['seed']).sample(range(meta['document_count']),50000))
digest=hashlib.sha256()
with open('data/patents_all_technologies.jsonl','rb') as f,gzip.open('sample.tmp','wb') as out:
    prev=-1
    for i in rows:
        raw=next(islice(f,i-prev-1,None))
        out.write(raw)
        digest.update(raw)
        prev=i
assert digest.hexdigest()=='51d423481fc17e849ab3f4c1d12e2b70fa44e17f44113d960abe70824c55ef8a'
Path('sample.tmp').replace('sample.jsonl.gz')
