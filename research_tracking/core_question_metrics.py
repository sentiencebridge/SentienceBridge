"""Validate complete Neural Core V21 summaries and log each training seed separately."""
import json
from pathlib import Path
from track import validate, track

SEEDS=(1472101,1472102)
ENTITIES=(4,6,7)
SPLITS=("seen","held")
FIELDS=("exact","n","count_exact","same_exact","masked_exact","changed_answer","changed_n")

def records(rows,commit):
    if not isinstance(rows,list) or len(rows)!=12:
        raise ValueError("expected twelve summary rows")
    indexed={}
    for row in rows:
        key=(row["seed"],row["entities"],row["split"])
        if key in indexed or key[0] not in SEEDS or key[1] not in ENTITIES or key[2] not in SPLITS:
            raise ValueError("invalid summary identity")
        n=1800 if key[2]=="seen" else 1440
        if any(type(row[k]) is not int for k in FIELDS) or row["n"]!=n or row["changed_n"]!=n//2:
            raise ValueError("invalid counts")
        if not (0<=row["count_exact"]<=n//2 and 0<=row["same_exact"]<=n//2 and row["exact"]==row["count_exact"]+row["same_exact"] and 0<=row["masked_exact"]<=n and 0<=row["changed_answer"]<=n//2):
            raise ValueError("inconsistent counts")
        indexed[key]=row
    hashes={r["benchmark_sha256"] for r in rows}
    if len(hashes)!=1:raise ValueError("mixed protocols")
    result=[]
    for seed in SEEDS:
        metrics={}
        for n in ENTITIES:
            for split in SPLITS:
                row=indexed[(seed,n,split)]
                for k in FIELDS:metrics[f"e{n}_{split}_{k}"]=row[k]
        result.append(validate(dict(track="neural-core",version="V21",commit=commit,benchmark_sha256=next(iter(hashes)),seed=seed,metrics=metrics)))
    return result

def ingest(path,directory):
    path=Path(path)
    if path.stat().st_size>32768:raise ValueError("oversized summary")
    doc=json.loads(path.read_text())
    if type(doc["source_run"]) is not int or doc["source_run"]<=0:raise ValueError("invalid source run")
    return [track(r,directory) for r in records(doc["rows"],doc["commit"])]
