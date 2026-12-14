"""Создать автономную страницу по уже рассчитанным выдачам."""
import sys
import gzip
import json
from pathlib import Path
from evaluate import judgments, queries, metrics

out=Path("human_results" if "--human" in sys.argv else "results")
ranks=json.load(open(out/"rankings.json"))
labels = judgments("human.csv" if "--human" in sys.argv else "qrels.csv")
pool = {doc for items in labels.values() for doc in items}
docs = {v["doc_id"]: [v["title"],v["abstract"]]
        for v in map(json.loads,gzip.open("sample.jsonl.gz")) if v["doc_id"] in pool}
data = {}
for q, text in queries.items():
    systems = {}
    for name, ids in ranks[q].items():
        systems[name] = [metrics(ids,labels[q]), ids[:10]]
    data[q] = [text, systems, labels[q]]
payload = json.dumps([data,docs],ensure_ascii=False).replace("<",r"\u003c")
page = Path("template.html").read_text().replace("DATA_HERE",payload)
(out/"explore.html").write_text(page.replace("LABELSOURCE","Ручная разметка" if "--human" in sys.argv else "Предварительные оценки ИИ"))
