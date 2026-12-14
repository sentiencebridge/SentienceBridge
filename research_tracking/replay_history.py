"""Rebuild reviewed CI evidence history from explicit local snapshots, no network."""
import argparse
import json
from pathlib import Path
from cycle_evidence import import_snapshot, validate_snapshot

def replay(paths, directory):
    if not 1<=len(paths)<=100:
        raise ValueError("Expected 1 to 100 reviewed snapshots")
    snapshots=[]
    for path in paths:
        path=Path(path)
        if path.stat().st_size>65536:
            raise ValueError("Snapshot too large")
        snapshots.append(validate_snapshot(json.loads(path.read_text(encoding="utf-8"))))
    ids=[]
    for rows in snapshots:
        ids.extend(import_snapshot(rows,directory))
    return {"snapshots":len(snapshots),"observations":len(ids),"unique_records":len(set(ids))}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",required=True,type=Path)
    p.add_argument("snapshots",nargs="+",type=Path)
    a=p.parse_args()
    print(json.dumps(replay(a.snapshots,a.directory)))
