"""Review snapshot provenance across ordered cycles, without claiming benchmark comparability."""
import argparse
import json
from pathlib import Path
from cycle_evidence import TRACKS, validate_snapshot

def summarize(paths):
    if not 1<=len(paths)<=100:
        raise ValueError("invalid snapshot count")
    runs={}
    tracks={name:{"source_runs":set(),"latest":None} for name in TRACKS}
    for path in paths:
        path=Path(path)
        if path.stat().st_size>65536:
            raise ValueError("snapshot too large")
        rows=validate_snapshot(json.loads(path.read_text(encoding="utf-8")))
        for row in rows:
            rid=row["source_run"]
            identity=(row["track"],row["version"],row["commit"],row["conclusion"])
            if rid in runs and runs[rid]!=identity:
                raise ValueError("conflicting source run identity")
            runs[rid]=identity
            t=tracks[row["track"]]
            t["source_runs"].add(rid)
            t["latest"]={k:row[k] for k in ("version","source_run","commit","conclusion")}
    return {"cycles":len(paths),"distinct_source_runs":len(runs),"tracks":{k:{"source_run_count":len(v["source_runs"]),"latest":v["latest"]} for k,v in tracks.items() if v["latest"] is not None},"scope":"reviewed CI evidence; not benchmark comparison or promotion"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshots",nargs="+",type=Path)
    print(json.dumps(summarize(p.parse_args().snapshots),sort_keys=True))
