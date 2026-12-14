"""Blind review of pooled results. No neural dependencies."""
import gzip,json,csv,random
from pathlib import Path
from evaluate import queries,judgments
corpus={v['doc_id']:v for v in map(json.loads,gzip.open('sample.jsonl.gz'))}
path=Path('human.csv')
if not path.exists():path.write_text('qid,doc_id,rel\n')
human=judgments(path)
draft=judgments()
pairs=[(q,d) for q in queries for d in draft[q]]
random.Random(20260605).shuffle(pairs)
pairs.sort(key=lambda t:t[0])
for i,(q,d) in enumerate(pairs,1):
    if d in human[q]:continue
    print(i,'/',len(pairs),q,queries[q],d,corpus[d]['title'],corpus[d]['abstract'],sep='\n')
    while True:
        y=input('0 нет / 1 часть / 2 решение / Enter сохранить и выйти > ').strip()
        if not y:raise SystemExit
        if y in ('0','1','2'):break
    with path.open('a',newline='') as f:csv.writer(f).writerow([q,d,y])
    human[q][d]=int(y)
print('Совпадение с черновиком:',sum(human[q][d]==draft[q][d] for q,d in pairs)/len(pairs))
print('Для итогового запуска используйте python3 compare.py --human')
